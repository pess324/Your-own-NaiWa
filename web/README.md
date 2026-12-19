# Your-own-NaiWa 图像处理大作业展示网站（Gradio 4.44.1）

本目录参照 [Wang-Zekai/PKU-image-processing-2026fall](https://github.com/Wang-Zekai/PKU-image-processing-2026fall) 的 Gradio 4.44.1 工程环境与模块化组织方式（`web_demo.py` + `UI.py` + `functions.py` + `requirements.txt`），为 **Your-own-NaiWa** 奶蛙表情指令编辑项目构建了一套完整的交互式展示网站。

> **当前阶段说明（未部署状态）**：
> 本网站默认运行在 **Mock 演示模式（`--backend mock`）**，**不需要 GPU、不需要安装 PyTorch / Diffusers、也不需要下载 16GB 基座模型**，即可在本地 CPU 环境中启动并完整体验全部界面、预处理、实验报告展示与表情包打包流程。
> 真实模型的加载与推理接口已在 [`model_interface.py`](model_interface.py) 中完整预留，后续部署与接入方式请见 [**`INTEGRATION_GUIDE.md`**](INTEGRATION_GUIDE.md)。

---

## 一、目录结构

```text
web/
├── requirements.txt              # 与 PKU-image-processing-2026fall 完全一致的 Gradio 4.44.1 依赖
├── web_demo.py                   # 网站主入口（组装 5 个标签页、状态横幅、跨页联动与 CLI 参数）
├── UI.py                         # 5 个核心功能标签页的 Gradio 界面定义
├── functions.py                  # 业务逻辑、本地图像处理（热力图/拼图/ZIP/配字）与回调封装
├── model_interface.py            # 模型推理抽象层（EditRequest/EditResult 契约 + Mock/Local/Remote 适配器）
├── inference_server_template.py  # 独立 GPU 推理服务 FastAPI 参考模板（前后端分离部署时使用）
├── test_web_app.py               # 零 GPU 自动化单元测试与接口契约校验脚本
├── README.md                     # 本文件：功能说明与本地运行指南
└── INTEGRATION_GUIDE.md          # 模型接口接入与部署教程（单机直连 / 远程 API / 自定义后端）
```

---

## 二、五大核心功能模块

网站顶部提供全局**后端运行状态横幅**（实时显示当前是 Mock 演示模式、单机 GPU 模式还是远程 API 模式，以及模型 ID、设备与健康检查信息），主体包含 5 个标签页：

### 1. 模块一：单图表情编辑（`1. 单图表情编辑`）
- **输入方式**：
  - 点击内置测试集样例画廊一键载入 4 个未见测试角色（兵马俑奶蛙、盘腿比嘘奶蛙、栏杆坐姿奶蛙、羽翼持剑奶蛙）；
  - 支持上传本地图片、剪贴板粘贴或摄像头拍摄。
- **编辑指令**：
  - 支持训练覆盖的全部 6 种标准动作表情：
    1. `01-laugh` — 捧腹大笑
    2. `02-happy-tears` — 笑到流泪
    3. `03-sad-tears` — 伤心哭泣
    4. `04-thinking` — 扶头沉思
    5. `05-speechless` — 无语
    6. `06-surprised` — 抱头惊讶
  - 实时显示对应的标准指令（`CANONICAL_PROMPTS`），并提供下拉框快捷试用训练增广覆盖的中/英文同义短指令（`PROMPT_VARIANTS`）；
  - 支持自由输入自定义编辑指令（非空时自动覆盖预设）。
- **推理与预处理参数**（与 `lora/infer.py` 及 HF 模型说明页完全对齐）：
  - 权重选择：`checkpoint-2000`（默认最优）、`checkpoint-1500`、`base`（关闭 LoRA）、`merged`（已合并权重）；
  - `lora_scale`（0.0–1.2，默认 1.0）、`steps`（20–50，默认 50，提供 28 步快速预览 / 50 步标准质量快捷按钮）、`guidance_scale`（1.0–7.0，默认 4.0）、`resolution`（512 / 768 / 1024，默认 768）、`seed`（含一键随机种子）；
  - 白底正方形预处理开关 `to_square` 及四周留白比例调节。
- **输出结果**：
  - 预处理后的模型实际输入图、编辑输出无损 PNG 图、像素级差异热力图（直观标出改动区域）、含 MAE/显著变化占比/PSNR/耗时的参数报告；
  - 支持一键将编辑结果发送到「模块五 · 表情包配字导出」。
- **Mock 模式说明**：
  - 若输入匹配内置 4 个测试角色且选择预设表情，自动返回 `report/comparisons/singles/` 中的真实预计算结果；
  - 若上传自定义图片或使用自定义指令，返回带完整调用参数水印的占位预览图，便于验证参数透传与交互链路。

### 2. 模块二：一键生成六连表情包（`2. 六连表情包生成`）
- 对应 HF 教程中的批量生成脚本 `naiwa_edit.py`；
- 输入一张奶蛙底图，勾选任意子集（默认全选 6 种表情），共享同一套种子与推理参数批量生成；
- 同时输出：**3×2 结果画廊**、带中文标注的**拼图总览（Contact Sheet）**，以及可一键下载的 **ZIP 压缩包**（内含每张无损 PNG、`contact_sheet.png` 和记录完整参数的 `manifest.json`）。

### 3. 模块三：基座模型 vs LoRA 同种子对比（`3. 基座 vs LoRA 对比`）
- 对应 `lora/infer.py --compare_base`；
- 在完全相同的随机种子、分辨率、步数和 CFG 条件下，同时调用关闭 LoRA 的基座模型与启用 LoRA 的微调模型；
- 输出四联对比视图（① 预处理原图、② 原模型输出、③ LoRA 微调输出、④ `|LoRA − 原模型|` 像素差异热力图）及定量变化统计表（MAE、显著变化区域占比、最大通道差）。

### 4. 模块四：训练报告与测试集展示（`4. 训练报告与测试集展示`）
- **100% 本地静态资产驱动，无需 GPU，开箱即看真实实验成果**：
  - **测试集交互式四图对比**：自由组合 6 种表情 × 4 个未见测试角色，浏览 `原图 / 数据集目标图 GT / 原模型 Base / LoRA 2000步`，并可展开单动作 4 例拼图与 6 动作总览图；
  - **训练步数演进滑块**：拖动步数（`0 → 500 → 1000 → 1500 → 2000`）交互查看 `report/validation_grids/` 的验证集演进图与对应验证/测试 Loss；
  - **Loss 曲线与局限性总结**：展示 `fig1_train_loss.png`、`fig2_val_loss.png`、`fig3_test_loss.png`、全部 Checkpoint 指标表及定性结论。

### 5. 模块五：预处理与表情包工具箱（`5. 预处理与表情包工具箱`）
- **100% 本地 OpenCV / Pillow / NumPy 实时运行，无需 GPU**：
  - **白底正方形标准化（`to_square`）**：兼容非正方形图像和 RGBA 透明背景 PNG，支持可选自动去白边裁切、留白比例与画布背景色调节，统计前景主体占比，并支持一键发送到「模块一 · 单图表情编辑」；
  - **表情包配字与规格导出**：支持顶部/底部中英文多行配字、4 套经典描边配色方案、字号与描边粗细调节，一键导出 **240×240（微信表情规格）** / **512×512** / **768×768** 无损 PNG。

---

## 三、本地快速运行（零 GPU 演示 / 调试）

### 1. 环境准备

依赖与 `Wang-Zekai/PKU-image-processing-2026fall` 完全一致（Python 3.11 + Gradio 4.44.1）：

```bash
# 如已有配置好的课程 Gradio 4.44.1 Conda 环境（例如 image-process-hw1），直接激活复用即可：
conda activate image-process-hw1

# 若需全新安装前端运行环境：
cd web
python -m pip install -r requirements.txt
```

### 2. 启动本地演示（默认 Mock 模式，不加载大模型）

```bash
cd web
python web_demo.py
```

启动后在浏览器访问：[http://127.0.0.1:8088/](http://127.0.0.1:8088/)

常用启动参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--backend` | `mock`（或读取 `NAIWA_BACKEND`） | 推理后端：`mock` / `local` / `remote` |
| `--host` | `127.0.0.1` | 监听地址（云服务器对外服务时改为 `0.0.0.0`） |
| `--port` | `8088` | 监听端口（与课程展示模板保持一致） |
| `--queue-size` | `8` | 推理队列最大等待数（单卡并发限制为 1） |
| `--low-vram` | `False` | `local` 模式下启用 `enable_model_cpu_offload()`（约 12GB 显存） |
| `--api-url` | `None` | `remote` 模式下的远程 GPU 推理服务地址 |

### 3. 运行自动化自检测试

```bash
cd web
python test_web_app.py
```

测试脚本会在不依赖 GPU 的情况下完整校验：预处理函数、参数校验、Mock 预计算样例匹配与自定义图占位输出、六连表情包 ZIP 导出、A/B 对比热力图、报告读取、配字导出、Gradio Blocks 构建以及自定义后端注入接口。

---

## 四、模型接入与后续部署

当准备好 GPU 服务器或远端推理 API 时，请直接阅读：

- [**`INTEGRATION_GUIDE.md`**](INTEGRATION_GUIDE.md)：详细说明数据契约、单机 GPU 直连（`--backend local`）、前后端分离远程 API（`--backend remote` + `inference_server_template.py`）以及自定义 Python 后端接入方式。
