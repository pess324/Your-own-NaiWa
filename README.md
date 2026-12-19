# Your-own-NaiWa

奶蛙表情编辑项目的 LoRA 最终数据和六个动作的全量实验数据。

[下载数据集](https://github.com/pess324/Your-own-NaiWa/releases/tag/naiwa-datasets-2026-12-10)

## 模型

在 FLUX.2-klein-base-4B 上训练的 LoRA 权重已发布在 Hugging Face：
**[ledeix/naiwa-flux2-klein-lora](https://huggingface.co/ledeix/naiwa-flux2-klein-lora)**。
它的模型说明页里有完整的部署教程，包括环境安装、推理脚本、Gradio 网页服务，以及如何把 LoRA 合并进基座模型。

```python
import torch
from diffusers import Flux2KleinPipeline

pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-4B", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("ledeix/naiwa-flux2-klein-lora", adapter_name="naiwa")
```

- 训练与推理代码：[`lora/`](lora/)
- 训练结果报告（loss 曲线、checkpoint 选择、与原模型的生成对比）：[`report/`](report/)
- 交互式展示网站（Gradio 4.44.1 前端与预留模型接口，含功能说明与接入教程）：[`web/`](web/)（接口接入指南见 [`web/INTEGRATION_GUIDE.md`](web/INTEGRATION_GUIDE.md)）
