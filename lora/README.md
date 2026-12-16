# 奶蛙指令编辑 LoRA（FLUX.2-klein-base-4B）

输入一张奶蛙图片和一句编辑指令，输出编辑后的图片。本目录在 `black-forest-labs/FLUX.2-klein-base-4B` 上训练 LoRA。

## 文件

| 文件 | 作用 |
|---|---|
| `naiwa_data.py` | 读取 metadata，按文件名识别 6 种编辑类型，提供指令改写（增广） |
| `flux2_utils.py` | latent 编码、位置 id、时间步采样、transformer 前向（复用 diffusers pipeline 的静态方法） |
| `precompute.py` | 预计算文本 embedding（Qwen3-4B）和 VAE latent，训练时不再加载这两个模型 |
| `train_lora.py` | LoRA 训练：flow matching 损失，定期计算 val loss、生成验证图、保存 checkpoint |
| `infer.py` | 单张编辑或在 val/test 集上批量出对比图 |

## 运行步骤（Linux + NVIDIA GPU）

```bash
pip install -r requirements.txt

# 1. 数据：下载 release 中的 naiwa-lora-final.zip，解压到 ../data/
unzip naiwa-lora-final.zip -d ../data/      # 得到 ../data/LoRA最终数据集/

# 2. 预计算（单卡，约 13GB 显存；24GB 卡建议加 --batch_size 4）
python precompute.py --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res1024 --resolution 1024

# 3. 训练
accelerate launch train_lora.py \
  --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res1024 \
  --output_dir ../outputs/naiwa-r32 --validate_at_start

tensorboard --logdir ../outputs/naiwa-r32/logs   # loss / val_loss / 验证图

# 4. 推理
python infer.py --lora ../outputs/naiwa-r32/final --image 我的奶蛙.png --prompt "让它哭" --out out.png
python infer.py --lora ../outputs/naiwa-r32/final --split test --data_root ../data/LoRA最终数据集 \
  --out_dir ../outputs/naiwa-r32/test_vis --compare_base
```

## 显存与耗时（RTX 3090 24GB，估算，未实测）

训练时显卡上只有 4B transformer（bf16 约 7.7GB）。文本 embedding 和 latent 都已预计算。梯度检查点默认开启。

| 分辨率 | 单卡显存 | 每样本耗时 | 3000 步：单卡 | 3000 步：4 卡 |
|---|---|---|---|---|
| 512 | 约 13GB | 约 2.5s | 约 8h | 约 2h |
| 768 | 约 15GB | 约 5s | 约 17h | 约 4.5h |
| 1024 | 约 17–20GB（偏紧） | 约 10s | 约 33h | 约 8h |

正式训练前，先用 `--max_train_steps 20` 试跑，以进度条的每步耗时和 `nvidia-smi` 的显存峰值为准。推理时 `infer.py --resolution` 应与训练分辨率一致。

### 单卡 3090

```bash
python precompute.py --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res512 --resolution 512 --batch_size 4

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch train_lora.py \
  --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res512 --output_dir ../outputs/naiwa-r32-512 \
  --max_train_steps 1500 --val_loss_steps 500 --val_loss_max_samples 24 --validate_at_start
```

### 4 卡 3090（数据并行，代码无需修改）

```bash
CUDA_VISIBLE_DEVICES=0 python precompute.py --data_root ../data/LoRA最终数据集 \
  --cache_dir ../cache/res768 --resolution 768 --batch_size 4

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch \
  --multi_gpu --num_processes 4 --mixed_precision bf16 train_lora.py \
  --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res768 --output_dir ../outputs/naiwa-r32-768 \
  --gradient_accumulation_steps 1 --val_loss_max_samples 24 --validate_at_start
```

- 每卡 batch 1 × 4 卡，等效 batch 为 4，与单卡默认的“batch 1 × 累积 4 步”相同，超参数不用改，耗时约为单卡的 1/4。如果保留 `--gradient_accumulation_steps 4`，等效 batch 会变成 16。
- 每张卡各持有一份完整模型，显存占用与单卡相同。验证和保存只在主卡上进行，期间其他卡会等待。
- 如果多卡启动后卡住不动（消费级显卡在没有 NVLink 时较常见），在命令前加 `NCCL_P2P_DISABLE=1`。

## 训练方法

- 输入序列为 `[目标图噪声 token ; 原图 token]`，原图 token 的位置 id 取 t=10。这与 `Flux2KleinPipeline(image=...)` 推理时的输入完全一致，因此训练出的 LoRA 可以直接用官方 pipeline 加载。
- 损失：`x_σ = (1-σ)x0 + σε`，预测 `ε - x0`，只在目标图 token 上计算 MSE。
- 时间步：默认 `--timestep_sampling shift`，按推理时同样的分辨率相关偏移来采样 σ，使训练和推理的噪声分布一致。
- LoRA：默认 rank 32，`--lora_targets all`（注意力 + 双流块的文本投影与 FFN，约 48M 参数）。`attn` 与 diffusers 官方脚本的默认设置相同。
- 默认 3000 步，等效 batch 为 4（约 10 个 epoch），学习率 1e-4。每 250 步计算一次 val loss（固定噪声），每 500 步生成验证图（每行依次为原图、数据集目标、模型输出）并保存 checkpoint。
- 增广：原图和目标图同步水平翻转；以 50% 概率把长指令换成同义的短/中/英文指令（见 `naiwa_data.PROMPT_VARIANTS`）。

可以对比的实验：rank 16/32/64、`attn` 与 `all`、是否开启指令增广、分辨率 512 与 1024、`--lora_scale` 0.6–1.2。

## 数据检查结论（naiwa-lora-final.zip）

- 236 张原图，1395 组配对：train 1173、val 114、test 108。所有引用的文件都存在，没有重复配对。
- 所有图像都是 1024×1024 RGB，原图和目标图尺寸一致，没有透明通道。
- 按原图系列（p004、p006 等，共 37 个系列）划分 train/val/test，系列之间不重叠，不存在泄漏。6 种编辑在每个划分中分布均衡。
- 只有 6 条固定指令。如果不做增广，模型容易只认这 6 句原话，所以训练时默认开启指令改写。
- 没有“不编辑/还原”类样本，也没有组合编辑（例如“笑着流泪并抱头”）。LoRA 能可靠支持的编辑就是这 6 类动作和表情。
