# Your-own-NaiWa 模型接口规范与接入指南

本文档面向负责后续模型部署与接口联调的开发者，详细说明 `web/` 展示网站预留的模型接口契约、三种零改前端代码的接入方式（单机 GPU 直连 / 远程 HTTP 推理服务 / 自定义 Python 后端）、Gradio API 端点以及常见问题排障。

---

## 一、架构总览

前端界面（`UI.py`）与业务逻辑（`functions.py`）**完全不直接导入 `torch` 或 `diffusers`**，所有模型推理均通过 `model_interface.py` 中的 `NaiWaModelBackend` 抽象层路由：

```text
Gradio Web UI (UI.py / web_demo.py)
        │  单图编辑 / 六连表情包 / Base vs LoRA 对比 / 健康检查
        ▼
业务处理层 (functions.py)
        │  参数解析、差异热力图、拼图总览、ZIP 打包
        ▼
模型抽象接口层 (model_interface.py :: NaiWaModelBackend)
        ├── MockNaiWaBackend       (--backend mock，默认，零 GPU 演示)
        ├── LocalDiffusersBackend  (--backend local，单机 GPU 直连 FLUX.2-klein + LoRA)
        ├── RemoteHTTPBackend      (--backend remote，HTTP 调用独立 GPU 推理服务)
        └── CustomBackend          (继承 NaiWaModelBackend，自定义接入)
```

---

## 二、核心接口契约（`model_interface.py`）

### 1. 请求数据结构：`EditRequest`

| 字段 | 类型 | 默认值 | 取值范围 / 说明 |
| --- | --- | --- | --- |
| `image` | `PIL.Image.Image` | 必填 | 原始输入奶蛙图（内部会自动处理 RGBA 透明背景转白底 RGB） |
| `prompt` | `str` | 必填 | 最终发送给模型的编辑指令（支持中文/英文） |
| `edit_key` | `str \| None` | `None` | 可选预设键名：`01-laugh` / `02-happy-tears` / `03-sad-tears` / `04-thinking` / `05-speechless` / `06-surprised` |
| `seed` | `int` | `0` | 随机种子，`0` ～ `4294967295` |
| `steps` | `int` | `50` | 去噪步数，`1` ～ `100`（50 步效果最佳，28 步速度约翻倍） |
| `guidance_scale` | `float` | `4.0` | CFG 引导强度，`0.5` ～ `15.0`（训练与评估使用 `4.0`，建议 `3.0`～`5.0`） |
| `lora_scale` | `float` | `1.0` | LoRA 权重强度，`0.0` ～ `2.0`（建议 `0.5`～`1.0`；`0.0` 表示关闭 LoRA） |
| `resolution` | `int` | `768` | 推理分辨率，支持 `512` / `768`（训练分辨率）/ `1024` |
| `checkpoint` | `str` | `"checkpoint-2000"` | 权重选项：`checkpoint-2000` / `checkpoint-1500` / `base` / `merged` |
| `use_lora` | `bool` | `True` | 是否启用 LoRA（与 `checkpoint != "base"` 共同控制） |
| `preprocess_square` | `bool` | `True` | 是否执行 `to_square()` 居中白底正方形缩放预处理 |
| `padding_ratio` | `float` | `0.0` | `to_square()` 四周留白比例，`0.0` ～ `0.35` |
| `extra` | `dict[str, Any]` | `{}` | 预留扩展字段，用于传递自定义后端专有参数 |

### 2. 返回数据结构

- **`EditResult`**：`image`（编辑后 `PIL.Image`）、`preprocessed_input`、`prompt_used`、`seed`、`elapsed_seconds`、`backend_name`、`is_mock`、`metadata`
- **`CompareResult`**：`preprocessed_input`、`base_image`、`lora_image`、`prompt_used`、`seed`、`elapsed_seconds`、`backend_name`、`is_mock`、`metadata`
- **`PackResult`**：`items`（`list[tuple[edit_key, 中文标签, PIL.Image]]`）、`preprocessed_input`、`elapsed_seconds`、`backend_name`、`is_mock`、`metadata`
- **`BackendStatus`**：`backend_name`、`mode`、`ready`、`is_mock`、`model_id`、`lora_id`、`device`、`details`

### 3. 抽象基类方法：`NaiWaModelBackend`

```python
class NaiWaModelBackend(ABC):
    backend_name: str = "abstract"

    @abstractmethod
    def health_check(self) -> BackendStatus: ...

    @abstractmethod
    def edit_image(self, request: EditRequest) -> EditResult: ...

    # 以下方法已有默认实现（基于 edit_image），如后端支持批处理/显存优化可按需覆写：
    def compare_base_vs_lora(self, request: EditRequest) -> CompareResult: ...
    def generate_pack(self, image, edit_keys, *, ...) -> PackResult: ...
    def unload(self) -> None: ...
```

---

## 三、三种模型接入方式

### 方式 A：单机 GPU 直连（`--backend local`，最简单）

适用于 Web 界面与 GPU 模型部署在同一台 Linux/Windows 显卡服务器上的场景。`LocalDiffusersBackend` 已完整内置了 [ledeix/naiwa-flux2-klein-lora](https://huggingface.co/ledeix/naiwa-flux2-klein-lora) 与 [`../lora/infer.py`](../lora/infer.py) 的加载与推理逻辑。

#### 第 1 步：安装 GPU 推理环境（Python >= 3.10）

```bash
# 1) 安装与驱动匹配的 PyTorch（RTX 50 系 / RTX 6000 Blackwell 需 cu128 及以上）
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2) 安装模型依赖（diffusers >= 0.43.0 起支持 FLUX.2 Klein）
pip install "diffusers>=0.43.0" "transformers>=4.57" accelerate "peft>=0.17" safetensors pillow

# 3) 安装网页前端依赖（如尚未安装）
pip install -r web/requirements.txt

# 4) 验证 GPU 可用
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

> **提示**：如遇到 `huggingface-hub` 版本冲突（`diffusers` 新版通常需要较新的 `huggingface-hub`），优先满足 `diffusers` 所需的 `huggingface-hub` 版本；Gradio 4.44.1 的基础 Web 组件仅使用 `huggingface-hub` 做少量辅助检查。如果希望彻底隔离依赖，推荐使用**方式 B（前后端分离）**。

#### 第 2 步：下载权重（可选，首次运行也会自动下载）

```bash
# 国内服务器建议先配置镜像：
export HF_ENDPOINT=https://hf-mirror.com

hf download black-forest-labs/FLUX.2-klein-base-4B --local-dir ./FLUX.2-klein-base-4B
hf download ledeix/naiwa-flux2-klein-lora --local-dir ./naiwa-lora
```

基座模型同样可从 ModelScope 下载（同名仓库 `black-forest-labs/FLUX.2-klein-base-4B`）。

#### 第 3 步：切换为 `local` 后端启动网站

```bash
cd web

# 24GB 及以上显存（RTX 3090 / 4090 / A10 / RTX 6000D 等）：
python web_demo.py \
  --backend local \
  --base-model ../FLUX.2-klein-base-4B \
  --lora-model ../naiwa-lora \
  --host 0.0.0.0 --port 8088

# 12GB 显存显卡（启用 CPU offload）：
python web_demo.py \
  --backend local \
  --low-vram \
  --host 0.0.0.0 --port 8088
```

若使用已融合 LoRA 的本地权重（参见 HF 模型卡第 6 节 `fuse_lora()` + `save_pretrained()`），可额外传入：

```bash
python web_demo.py --backend local --merged-model /path/to/naiwa-flux2-klein-merged
```

或在环境变量中统一配置：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `NAIWA_BACKEND` | `mock` | 设为 `local` 或 `remote` |
| `NAIWA_BASE_MODEL` | `black-forest-labs/FLUX.2-klein-base-4B` | 基座模型 ID 或本地目录 |
| `NAIWA_LORA_MODEL` | `ledeix/naiwa-flux2-klein-lora` | LoRA 仓库 ID 或本地目录 |
| `NAIWA_MERGED_MODEL` | 空 | 可选，融合后模型目录 |
| `NAIWA_LOW_VRAM` | `0` | 设为 `1` / `true` 开启 `enable_model_cpu_offload()` |
| `NAIWA_DEVICE` | `cuda` | 推理设备 |

---

### 方式 B：前后端分离，通过远程 HTTP API 接入（`--backend remote`，推荐生产/课程展示）

优点：
- **依赖完全隔离**：前端机保持干净的 Gradio 4.44.1 环境（如 `image-process-hw1`），GPU 机保持最新 `torch` + `diffusers` 环境，零版本冲突；
- **弹性部署**：可在本地电脑或轻量 CPU 服务器跑前端网页，通过内网或 SSH 隧道连接 AutoDL / 实验室 GPU 节点。

#### 第 1 步：在 GPU 服务器上启动推理服务

仓库已提供参考实现 [`inference_server_template.py`](inference_server_template.py)（基于 FastAPI + `LocalDiffusersBackend`）：

```bash
# 在 GPU 服务器上安装 uvicorn（FastAPI 已包含）
pip install uvicorn fastapi

# 启动推理服务（按需设置鉴权密钥 NAIWA_API_KEY）
cd web
NAIWA_SERVER_BACKEND=local \
NAIWA_BASE_MODEL=/path/to/FLUX.2-klein-base-4B \
NAIWA_LORA_MODEL=/path/to/naiwa-lora \
NAIWA_API_KEY="your-secret-token" \
uvicorn inference_server_template:app --host 0.0.0.0 --port 8000
```

如需通过 SSH 端口转发将云服务器 8000 端口映射到本地：

```bash
ssh -L 8000:127.0.0.1:8000 user@your-gpu-server
```

#### 第 2 步：在前端机上启动 Gradio 网站

```bash
cd web
python web_demo.py \
  --backend remote \
  --api-url http://127.0.0.1:8000 \
  --api-key "your-secret-token" \
  --host 127.0.0.1 --port 8088
```

也可通过环境变量配置：`NAIWA_BACKEND=remote`、`NAIWA_API_URL`、`NAIWA_API_KEY`、`NAIWA_API_TIMEOUT`（默认 `180` 秒）。

#### 第 3 步：HTTP REST API 协议规范（如需自行实现服务端）

若不使用 `inference_server_template.py`，任意语言/框架实现以下 3 个接口即可直接对接 `RemoteHTTPBackend`：

1. **`GET /health`**（用于前端顶部状态栏检查）
   - 响应 `200 OK`：
     ```json
     {
       "ready": true,
       "is_mock": false,
       "model_id": "black-forest-labs/FLUX.2-klein-base-4B",
       "lora_id": "ledeix/naiwa-flux2-klein-lora",
       "device": "NVIDIA RTX 6000D",
       "details": "Model loaded and ready."
     }
     ```

2. **`POST /v1/edit`**（单图编辑，六连表情包也会循环调用此接口）
   - 请求头：`Content-Type: application/json`，可选 `Authorization: Bearer <NAIWA_API_KEY>`
   - 请求体：
     ```json
     {
       "image_base64": "<PNG 图像的 Base64 字符串>",
       "prompt": "让图中的奶蛙双手捂住肚子……",
       "edit_key": "01-laugh",
       "seed": 0,
       "steps": 50,
       "guidance_scale": 4.0,
       "lora_scale": 1.0,
       "resolution": 768,
       "checkpoint": "checkpoint-2000",
       "use_lora": true,
       "preprocess_square": false,
       "extra": {}
     }
     ```
   - 响应 `200 OK`：
     ```json
     {
       "image_base64": "<输出 PNG 图像的 Base64 字符串>",
       "prompt_used": "让图中的奶蛙双手捂住肚子……",
       "seed": 0,
       "elapsed_seconds": 28.4,
       "is_mock": false,
       "metadata": {"checkpoint": "checkpoint-2000"}
     }
     ```

3. **`POST /v1/compare`**（可选；若返回 `404`，客户端会自动回退为调用两次 `/v1/edit`）
   - 请求体同 `/v1/edit`；
   - 响应 `200 OK`：
     ```json
     {
       "base_image_base64": "<原模型输出 PNG Base64>",
       "lora_image_base64": "<LoRA 输出 PNG Base64>",
       "prompt_used": "...",
       "seed": 0,
       "elapsed_seconds": 56.1,
       "is_mock": false,
       "metadata": {}
     }
     ```

---

### 方式 C：自定义 Python 后端注入（无需修改任何前端代码）

如果你希望接入 ComfyUI、vLLM-Omni、TensorRT、其他微调实验 checkpoint 或多卡推理池，只需继承 `NaiWaModelBackend` 并在启动前注册或注入即可：

```python
import time
from model_interface import (
    BackendStatus,
    EditRequest,
    EditResult,
    NaiWaModelBackend,
    set_active_backend,
    to_square,
)
from web_demo import build_demo


class MyCustomNaiWaBackend(NaiWaModelBackend):
    backend_name = "my_custom_engine"

    def health_check(self) -> BackendStatus:
        return BackendStatus(
            backend_name=self.backend_name,
            mode="custom",
            ready=True,
            is_mock=False,
            model_id="my-base-model",
            lora_id="my-lora-v2",
            device="cuda:0",
            details="自定义推理引擎已就绪",
        )

    def edit_image(self, request: EditRequest) -> EditResult:
        t0 = time.perf_counter()
        inp = to_square(request.image, size=request.resolution) if request.preprocess_square else request.image
        # 在此处替换为你的模型推理调用，返回 PIL.Image.Image
        out_img = run_my_model(
            image=inp,
            prompt=request.prompt,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            lora_scale=request.lora_scale,
        )
        return EditResult(
            image=out_img,
            preprocessed_input=inp,
            prompt_used=request.prompt,
            seed=request.seed,
            elapsed_seconds=time.perf_counter() - t0,
            backend_name=self.backend_name,
            is_mock=False,
            metadata={"checkpoint": request.checkpoint},
        )


if __name__ == "__main__":
    set_active_backend(MyCustomNaiWaBackend())
    demo = build_demo()
    demo.queue(max_size=8).launch(server_name="127.0.0.1", server_port=8088)
```

也可以使用 `register_backend("my_engine", MyCustomNaiWaBackend)` 注册到工厂中，然后通过 `NAIWA_BACKEND=my_engine` 动态切换。

---

## 四、已暴露的 Gradio API 端点一览

所有核心按钮均设置了稳定的 `api_name`，方便使用 `gradio_client` 或自动化评测脚本直接调用：

| `api_name` | 所属模块 | 作用 |
| --- | --- | --- |
| `backend_health` | 全局顶部栏 | 获取当前后端健康状态 Markdown |
| `single_edit` | 模块一 | 单图表情编辑（返回预处理图、输出图、差异热力图、参数报告） |
| `generate_sticker_pack` | 模块二 | 一键生成多表情画廊、拼图总览与 ZIP 下载路径 |
| `compare_base_lora` | 模块三 | 同种子 Base vs LoRA 四联对比与定量报告 |
| `browse_report_sample` | 模块四 | 读取指定表情与角色的测试集四图对比 |
| `browse_validation_step` | 模块四 | 读取指定训练步数（0～2000）的验证集演进网格 |
| `preprocess_to_square` | 模块五 | 执行本地白底正方形标准化预处理 |
| `render_sticker_caption` | 模块五 | 本地渲染表情包配字并导出无损 PNG |

---

## 五、部署注意事项与常见问题

1. **并发与队列控制**：
   - 单张 GPU 同一时间仅适合执行一次 FLUX.2-klein 推理。`UI.py` 中已对模块一、二、三的推理事件统一绑定 `concurrency_id="naiwa_gpu_infer", concurrency_limit=1`，`web_demo.py` 默认开启 `demo.queue(max_size=8)`，`LocalDiffusersBackend` 内部亦带有线程锁，避免多用户同时请求导致 OOM。
   - 模块四（报告展示）与模块五（本地预处理/配字）均不占用 GPU 推理队列，可并发即时响应。
2. **显存与推理耗时参考**（源自 HF 模型说明页实测）：
   - 全 GPU 模式：约 18GB 显存（24GB 显卡如 3090 / 4090 / A10 / 6000D 均可稳定运行）；768×768、50 步约 30 秒/张（28 步约 15 秒/张）；
   - `--low-vram` 模式（`enable_model_cpu_offload()`）：约 12GB 显存可用，速度会明显变慢；若仍显存紧张，可在前端将分辨率降至 `512`。
3. **输入与效果建议**：
   - 模型在 768×768 白底、单角色居中的奶蛙图上训练，建议非标准图片先通过模块五做「白底正方形标准化」或开启模块一的 `to_square` 预处理；
   - 改动幅度偏大或偏小时，优先微调 `lora_scale`（`0.5`～`1.0`）与 `guidance_scale`（`3.0`～`5.0`），或更换随机种子；
   - 复杂道具与指令动作冲突时（如手持长剑 vs 双手捂肚子）可能丢失道具，复杂服装精细纹理可能被轻微平滑，属当前 LoRA 已知边界。
4. **CUDA 报错 `no kernel image is available`**：
   - 常见于 Blackwell 架构显卡（RTX 50 系 / RTX 6000 Blackwell）安装了 cu126 及以下版本的 PyTorch，按方式 A 重新安装 `cu128` 或更高版本 PyTorch 即可。
