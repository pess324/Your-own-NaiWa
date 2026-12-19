# -*- coding: utf-8 -*-
"""Your-own-NaiWa Gradio 4.x 前端界面构建模块。

参考 Wang-Zekai/PKU-image-processing-2026fall 的 ``UI.py`` 组织方式：
将 5 个核心功能标签页拆分为独立的 ``create_demo_*`` 构建函数，
通过参数注入 ``functions.py`` 中的处理回调，保持界面层与模型推理层完全解耦。
"""

from __future__ import annotations

import random
from typing import Any, Callable

import gradio as gr

from functions import (
    BG_COLOR_MAP,
    TEXT_STYLE_MAP,
    VALIDATION_STEPS,
    load_sample_gallery,
    load_sample_image,
)
from model_interface import (
    CANONICAL_PROMPTS,
    CHECKPOINT_OPTIONS,
    EDIT_KEYS,
    EDIT_LABELS,
    PROMPT_VARIANTS,
    SAMPLE_CHARACTERS,
    SUPPORTED_RESOLUTIONS,
)

EDIT_RADIO_CHOICES = [(f"{EDIT_LABELS[k]} ({k})", k) for k in EDIT_KEYS]
CHECKPOINT_CHOICES = [(label, key) for key, label in CHECKPOINT_OPTIONS.items()]
SAMPLE_CHAR_CHOICES = [
    (f"{meta['title']} ({meta['family']})", sid) for sid, meta in SAMPLE_CHARACTERS.items()
]


def _default_sample_image():
    _, sample_ids = load_sample_gallery()
    if sample_ids:
        return load_sample_image(sample_ids[0])
    return None


def _prompt_variant_choices(edit_key: str) -> list[str]:
    return [CANONICAL_PROMPTS[edit_key], *PROMPT_VARIANTS.get(edit_key, [])]


# ---------------------------------------------------------------------------
# Tab 1: 单图表情编辑
# ---------------------------------------------------------------------------
def create_demo_single_edit(process: Callable[..., Any]) -> dict[str, Any]:
    sample_gallery_items, sample_ids = load_sample_gallery()
    default_img = _default_sample_image()
    default_edit = EDIT_KEYS[0]

    gr.Markdown("## 模块一：奶蛙单图指令编辑（FLUX.2-klein-base-4B + LoRA）")
    gr.Markdown(
        "上传一张奶蛙图片（推荐**白底、单角色居中**）或点击下方内置测试集样例，选择 6 种标准表情之一或输入中/英文自然语言指令。"
        "模型会在尽量保持角色材质、服装与背景的前提下，只重绘表情与手部动作。"
    )

    with gr.Row():
        with gr.Column(scale=5, min_width=320):
            if sample_gallery_items:
                sample_gallery = gr.Gallery(
                    value=sample_gallery_items,
                    label="内置测试集样例（点击一键载入，Mock 模式下可预览真实预计算结果）",
                    columns=4,
                    rows=1,
                    height=135,
                    object_fit="contain",
                    allow_preview=False,
                    interactive=False,
                )
            else:
                sample_gallery = None

            input_image = gr.Image(
                value=default_img,
                sources=["upload", "webcam", "clipboard"],
                type="numpy",
                format="png",
                label="输入奶蛙图片（支持拖拽上传 / 粘贴 / 摄像头）",
                height=300,
            )

            edit_choice = gr.Radio(
                choices=EDIT_RADIO_CHOICES,
                value=default_edit,
                label="预设表情动作（训练覆盖的 6 类标准编辑）",
            )
            canonical_preview = gr.Textbox(
                value=CANONICAL_PROMPTS[default_edit],
                label="当前预设对应的标准指令（Canonical Prompt）",
                lines=3,
                interactive=False,
            )
            with gr.Row():
                variant_picker = gr.Dropdown(
                    choices=_prompt_variant_choices(default_edit),
                    value=None,
                    label="快捷试用同义指令（训练时已做中英文指令增广，选择后自动填入下方）",
                )
            custom_prompt = gr.Textbox(
                value="",
                label="自定义编辑指令（可选，填写非空内容时会覆盖上方预设标准指令）",
                placeholder="例如：让它哭 / 让奶蛙抱头惊讶 / Make the frog laugh out loud...",
                lines=2,
            )

            with gr.Row():
                fast_btn = gr.Button("快速预览（28 步）", size="sm")
                quality_btn = gr.Button("标准质量（50 步）", size="sm")
                rand_seed_btn = gr.Button("随机种子", size="sm")
                clear_prompt_btn = gr.Button("清空自定义指令", size="sm")

            with gr.Accordion("高级推理参数与预处理设置", open=False):
                checkpoint = gr.Dropdown(
                    choices=CHECKPOINT_CHOICES,
                    value="checkpoint-2000",
                    label="模型权重（Checkpoint）",
                    info="checkpoint-2000 在验证集与测试集 loss 均最低，为默认推荐权重。",
                )
                with gr.Row():
                    lora_scale = gr.Slider(
                        0.0,
                        1.2,
                        value=1.0,
                        step=0.05,
                        label="LoRA 强度（lora_scale）",
                        info="推荐 0.5～1.0；值越小越接近原模型，0 表示关闭 LoRA。",
                    )
                    guidance_scale = gr.Slider(
                        1.0,
                        7.0,
                        value=4.0,
                        step=0.5,
                        label="CFG 引导强度（guidance_scale）",
                        info="训练与评估默认使用 4.0（建议 3.0～5.0）。",
                    )
                with gr.Row():
                    steps = gr.Slider(
                        20,
                        50,
                        value=50,
                        step=1,
                        label="推理步数（steps）",
                        info="50 步质量最佳；28 步速度接近翻倍。",
                    )
                    resolution = gr.Radio(
                        choices=list(SUPPORTED_RESOLUTIONS),
                        value=768,
                        label="推理分辨率（正方形边长）",
                        info="模型在 768×768 上训练；显存紧张时可降至 512。",
                    )
                with gr.Row():
                    seed = gr.Number(
                        value=0,
                        precision=0,
                        minimum=0,
                        maximum=2**32 - 1,
                        label="随机种子（seed）",
                    )
                    preprocess_square = gr.Checkbox(
                        value=True,
                        label="启用白底正方形预处理（to_square）",
                        info="按长边缩放并居中贴至白底正方形，保持与训练分布一致。",
                    )
                padding_ratio = gr.Slider(
                    0.0,
                    0.25,
                    value=0.0,
                    step=0.01,
                    label="预处理四周留白比例",
                )

            run_btn = gr.Button("生成编辑结果", variant="primary")

        with gr.Column(scale=6, min_width=340):
            with gr.Row():
                preprocessed_out = gr.Image(
                    type="numpy",
                    format="png",
                    label="预处理后输入（实际送入模型）",
                    interactive=False,
                    height=290,
                )
                edited_out = gr.Image(
                    type="numpy",
                    format="png",
                    label="编辑输出结果（无损 PNG，可右上角下载）",
                    interactive=False,
                    height=290,
                )
            diff_out = gr.Image(
                type="numpy",
                format="png",
                label="像素变化热力图（亮色表示编辑幅度较大的区域）",
                interactive=False,
                height=240,
            )
            send_to_caption_btn = gr.Button("将编辑结果发送到「模块五 · 表情包配字导出」", size="sm")
            report_md = gr.Markdown("选择样例或上传图片后，点击 **「生成编辑结果」** 查看输出与参数报告。")

    def pick_sample(evt: gr.SelectData):
        idx = evt.index
        if isinstance(idx, int) and 0 <= idx < len(sample_ids):
            return load_sample_image(sample_ids[idx])
        return gr.update()

    def on_edit_change(key: str):
        return (
            CANONICAL_PROMPTS[key],
            gr.update(choices=_prompt_variant_choices(key), value=None),
        )

    if sample_gallery is not None:
        sample_gallery.select(pick_sample, outputs=[input_image], api_name=False)

    edit_choice.change(
        on_edit_change,
        inputs=[edit_choice],
        outputs=[canonical_preview, variant_picker],
        queue=False,
        api_name=False,
    )
    variant_picker.change(
        lambda text: text or "",
        inputs=[variant_picker],
        outputs=[custom_prompt],
        queue=False,
        api_name=False,
    )
    fast_btn.click(lambda: 28, outputs=[steps], queue=False, api_name=False)
    quality_btn.click(lambda: 50, outputs=[steps], queue=False, api_name=False)
    rand_seed_btn.click(lambda: random.randint(0, 2**31 - 1), outputs=[seed], queue=False, api_name=False)
    clear_prompt_btn.click(lambda: ("", None), outputs=[custom_prompt, variant_picker], queue=False, api_name=False)

    run_btn.click(
        process,
        inputs=[
            input_image,
            edit_choice,
            custom_prompt,
            checkpoint,
            lora_scale,
            steps,
            guidance_scale,
            resolution,
            seed,
            preprocess_square,
            padding_ratio,
        ],
        outputs=[preprocessed_out, edited_out, diff_out, report_md],
        concurrency_id="naiwa_gpu_infer",
        concurrency_limit=1,
        api_name="single_edit",
    )

    return {
        "input_image": input_image,
        "edited_out": edited_out,
        "send_to_caption_btn": send_to_caption_btn,
    }


# ---------------------------------------------------------------------------
# Tab 2: 一键生成六连表情包
# ---------------------------------------------------------------------------
def create_demo_sticker_pack(process: Callable[..., Any]) -> dict[str, Any]:
    sample_gallery_items, sample_ids = load_sample_gallery()
    default_img = _default_sample_image()

    gr.Markdown("## 模块二：一键生成奶蛙六连表情包")
    gr.Markdown(
        "对应部署教程中的批量生成脚本 `naiwa_edit.py`：输入一张奶蛙底图，按所勾选的表情批量生成整套角色一致的表情包，"
        "同时输出网格拼图总览与包含全部无损 PNG 及 `manifest.json` 的 ZIP 压缩包。"
    )

    with gr.Row():
        with gr.Column(scale=5, min_width=320):
            if sample_gallery_items:
                sample_gallery = gr.Gallery(
                    value=sample_gallery_items,
                    label="内置测试集样例（点击一键载入）",
                    columns=4,
                    rows=1,
                    height=135,
                    object_fit="contain",
                    allow_preview=False,
                    interactive=False,
                )
            else:
                sample_gallery = None

            input_image = gr.Image(
                value=default_img,
                sources=["upload", "webcam", "clipboard"],
                type="numpy",
                format="png",
                label="输入奶蛙底图",
                height=290,
            )
            selected_edits = gr.CheckboxGroup(
                choices=EDIT_RADIO_CHOICES,
                value=list(EDIT_KEYS),
                label="勾选要批量生成的表情",
            )
            with gr.Row():
                select_all_btn = gr.Button("全选 6 种表情", size="sm")
                rand_seed_btn = gr.Button("随机种子", size="sm")

            with gr.Accordion("批量推理参数", open=False):
                checkpoint = gr.Dropdown(
                    choices=CHECKPOINT_CHOICES,
                    value="checkpoint-2000",
                    label="模型权重",
                )
                with gr.Row():
                    lora_scale = gr.Slider(0.0, 1.2, value=1.0, step=0.05, label="LoRA 强度")
                    guidance_scale = gr.Slider(1.0, 7.0, value=4.0, step=0.5, label="CFG 引导强度")
                with gr.Row():
                    steps = gr.Slider(20, 50, value=50, step=1, label="推理步数")
                    resolution = gr.Radio(choices=list(SUPPORTED_RESOLUTIONS), value=768, label="分辨率")
                with gr.Row():
                    seed = gr.Number(value=0, precision=0, minimum=0, maximum=2**32 - 1, label="公共随机种子")
                    preprocess_square = gr.Checkbox(value=True, label="白底正方形预处理")
                padding_ratio = gr.Slider(0.0, 0.25, value=0.0, step=0.01, label="四周留白比例")

            run_btn = gr.Button("一键生成表情包并打包 ZIP", variant="primary")

        with gr.Column(scale=6, min_width=340):
            pack_gallery = gr.Gallery(
                label="批量生成结果画廊（点击可放大）",
                columns=3,
                rows=2,
                height=360,
                object_fit="contain",
                format="png",
                interactive=False,
            )
            contact_sheet = gr.Image(
                type="numpy",
                format="png",
                label="表情包拼图总览（Contact Sheet）",
                interactive=False,
                height=270,
            )
            zip_download = gr.File(label="下载整套表情包（ZIP：含所有 PNG + 总览图 + manifest.json）", interactive=False)
            status_md = gr.Markdown("勾选表情并点击 **「一键生成表情包并打包 ZIP」**。")

    def pick_sample(evt: gr.SelectData):
        idx = evt.index
        if isinstance(idx, int) and 0 <= idx < len(sample_ids):
            return load_sample_image(sample_ids[idx])
        return gr.update()

    if sample_gallery is not None:
        sample_gallery.select(pick_sample, outputs=[input_image], api_name=False)

    select_all_btn.click(lambda: list(EDIT_KEYS), outputs=[selected_edits], queue=False, api_name=False)
    rand_seed_btn.click(lambda: random.randint(0, 2**31 - 1), outputs=[seed], queue=False, api_name=False)

    run_btn.click(
        process,
        inputs=[
            input_image,
            selected_edits,
            checkpoint,
            lora_scale,
            steps,
            guidance_scale,
            resolution,
            seed,
            preprocess_square,
            padding_ratio,
        ],
        outputs=[pack_gallery, contact_sheet, zip_download, status_md],
        concurrency_id="naiwa_gpu_infer",
        concurrency_limit=1,
        api_name="generate_sticker_pack",
    )

    return {"input_image": input_image}


# ---------------------------------------------------------------------------
# Tab 3: 基座模型 vs LoRA 同种子对比
# ---------------------------------------------------------------------------
def create_demo_ab_compare(process: Callable[..., Any]) -> dict[str, Any]:
    sample_gallery_items, sample_ids = load_sample_gallery()
    default_img = _default_sample_image()
    default_edit = EDIT_KEYS[0]

    gr.Markdown("## 模块三：基座模型 vs LoRA 同种子 A/B 对比")
    gr.Markdown(
        "对应 `lora/infer.py --compare_base`：使用**完全相同的随机种子、分辨率、步数和 CFG**，分别运行原始基座模型（关闭 LoRA）"
        "与微调后的 LoRA 模型，并生成像素差异热力图与定量变化统计，直观验证 LoRA 在角色一致性与局部动作控制上的提升。"
    )

    with gr.Row():
        with gr.Column(scale=4, min_width=300):
            if sample_gallery_items:
                sample_gallery = gr.Gallery(
                    value=sample_gallery_items,
                    label="内置测试集样例（点击一键载入）",
                    columns=4,
                    rows=1,
                    height=130,
                    object_fit="contain",
                    allow_preview=False,
                    interactive=False,
                )
            else:
                sample_gallery = None

            input_image = gr.Image(
                value=default_img,
                sources=["upload", "webcam", "clipboard"],
                type="numpy",
                format="png",
                label="待对比的输入奶蛙图",
                height=260,
            )
            edit_choice = gr.Radio(
                choices=EDIT_RADIO_CHOICES,
                value=default_edit,
                label="选择对比表情",
            )
            custom_prompt = gr.Textbox(
                value="",
                label="自定义对比指令（可选，留空使用预设标准指令）",
                lines=2,
            )
            with gr.Accordion("对比参数设置", open=False):
                checkpoint = gr.Dropdown(
                    choices=[
                        (CHECKPOINT_OPTIONS["checkpoint-2000"], "checkpoint-2000"),
                        (CHECKPOINT_OPTIONS["checkpoint-1500"], "checkpoint-1500"),
                    ],
                    value="checkpoint-2000",
                    label="LoRA 权重版本",
                )
                lora_scale = gr.Slider(0.2, 1.2, value=1.0, step=0.05, label="LoRA 强度")
                steps = gr.Slider(20, 50, value=50, step=1, label="共同推理步数")
                guidance_scale = gr.Slider(1.0, 7.0, value=4.0, step=0.5, label="共同 CFG 强度")
                resolution = gr.Radio(choices=list(SUPPORTED_RESOLUTIONS), value=768, label="共同分辨率")
                seed = gr.Number(value=0, precision=0, minimum=0, maximum=2**32 - 1, label="共同随机种子")
                preprocess_square = gr.Checkbox(value=True, label="白底正方形预处理")
                padding_ratio = gr.Slider(0.0, 0.25, value=0.0, step=0.01, label="四周留白比例")

            run_btn = gr.Button("运行基座 vs LoRA 同种子对比", variant="primary")

        with gr.Column(scale=7, min_width=380):
            with gr.Row():
                src_out = gr.Image(type="numpy", format="png", label="① 预处理原图", interactive=False, height=265)
                base_out = gr.Image(type="numpy", format="png", label="② 原模型输出（无 LoRA）", interactive=False, height=265)
            with gr.Row():
                lora_out = gr.Image(type="numpy", format="png", label="③ LoRA 微调输出", interactive=False, height=265)
                diff_out = gr.Image(type="numpy", format="png", label="④ |LoRA − 原模型| 差异热力图", interactive=False, height=265)
            summary_md = gr.Markdown("点击左侧 **「运行基座 vs LoRA 同种子对比」** 查看四联对照与像素变化分析。")

    def pick_sample(evt: gr.SelectData):
        idx = evt.index
        if isinstance(idx, int) and 0 <= idx < len(sample_ids):
            return load_sample_image(sample_ids[idx])
        return gr.update()

    if sample_gallery is not None:
        sample_gallery.select(pick_sample, outputs=[input_image], api_name=False)

    run_btn.click(
        process,
        inputs=[
            input_image,
            edit_choice,
            custom_prompt,
            checkpoint,
            lora_scale,
            steps,
            guidance_scale,
            resolution,
            seed,
            preprocess_square,
            padding_ratio,
        ],
        outputs=[src_out, base_out, lora_out, diff_out, summary_md],
        concurrency_id="naiwa_gpu_infer",
        concurrency_limit=1,
        api_name="compare_base_lora",
    )

    return {"input_image": input_image}


# ---------------------------------------------------------------------------
# Tab 4: 实验结果与训练报告展示（100% 本地真实资产，无需 GPU）
# ---------------------------------------------------------------------------
def create_demo_report_showcase(process: Callable[..., Any]) -> dict[str, Any]:
    default_edit = EDIT_KEYS[0]
    default_sample = next(iter(SAMPLE_CHARACTERS))
    init_src, init_gt, init_base, init_lora, init_group, init_detail = process(
        "single", edit_key=default_edit, sample_id=default_sample
    )
    init_val_grid, init_val_md = process("validation_grid", step=2000)
    fig1, fig2, fig3, overview_img = process("figures")

    gr.Markdown("## 模块四：训练报告与测试集对比成果展示（本地真实实验数据）")
    gr.Markdown(
        "本标签页直接读取仓库 `report/` 中的全部实验图表与测试集未见角色生成结果（无需 GPU），"
        "完整展示 **FLUX.2-klein-base-4B** 上训练 2000 步 LoRA（rank=32, 48.2M 参数, 768×768）的定量与定性评估。"
    )

    gr.Markdown("### 1. 测试集交互式四图对比（未见角色家族）")
    with gr.Row():
        edit_selector = gr.Dropdown(
            choices=EDIT_RADIO_CHOICES,
            value=default_edit,
            label="选择编辑动作（6 类）",
        )
        char_selector = gr.Dropdown(
            choices=SAMPLE_CHAR_CHOICES,
            value=default_sample,
            label="选择测试集未见角色（4 例）",
        )
    detail_md = gr.Markdown(init_detail)
    with gr.Row():
        r_src = gr.Image(value=init_src, type="numpy", label="原图（Source）", interactive=False, height=250)
        r_gt = gr.Image(value=init_gt, type="numpy", label="数据集目标图（GT）", interactive=False, height=250)
        r_base = gr.Image(value=init_base, type="numpy", label="原模型（Base）", interactive=False, height=250)
        r_lora = gr.Image(value=init_lora, type="numpy", label="LoRA（Step 2000）", interactive=False, height=250)

    with gr.Accordion("展开当前动作 4 个测试角色整图对比 & 6 种动作总览图", open=False):
        group_grid = gr.Image(
            value=init_group,
            type="numpy",
            label="当前动作 4 例对比拼图（每行：原图 | 目标 | 原模型 | LoRA）",
            interactive=False,
        )
        gr.Image(
            value=overview_img,
            type="numpy",
            label="全部 6 种编辑总览对比（compare_overview.jpg）",
            interactive=False,
        )

    gr.Markdown("### 2. 训练步数演进与 Checkpoint 选择（Step 0 → Step 2000）")
    step_slider = gr.Slider(
        minimum=VALIDATION_STEPS[0],
        maximum=VALIDATION_STEPS[-1],
        step=500,
        value=2000,
        label="拖动查看不同训练步数的验证集生成效果（0 步即未加 LoRA 的原模型）",
    )
    step_md = gr.Markdown(init_val_md)
    val_grid_img = gr.Image(
        value=init_val_grid,
        type="numpy",
        label="验证集生成网格（每行依次为：原图 → 目标图 → 模型输出）",
        interactive=False,
    )

    gr.Markdown("### 3. Loss 曲线、核心指标与局限性总结")
    with gr.Row():
        gr.Image(value=fig1, type="numpy", label="训练 Loss（随机 σ）", interactive=False, height=270)
        gr.Image(value=fig2, type="numpy", label="验证集 Loss（24 对固定噪声）", interactive=False, height=270)
        gr.Image(value=fig3, type="numpy", label="测试集 Loss（108 对未见角色）", interactive=False, height=270)

    gr.Markdown(
        """
| 模型版本 | 验证集 Loss（24 对） | 测试集 Loss（108 对） | 测试集相对原模型 |
| --- | ---: | ---: | ---: |
| 原模型（不加 LoRA） | 0.2778 | 0.3128 | — |
| checkpoint-500 | 0.2510 | 0.2787 | −10.9% |
| checkpoint-1000 | 0.2477 | 0.2754 | −11.9% |
| checkpoint-1500（次优） | 0.2475 | 0.2752 | −12.0% |
| **checkpoint-2000（最优 · 推荐）** | **0.2463** | **0.2745** | **−12.2%** |

**核心定性结论与已知局限**：
- **角色与场景一致性显著提升**：原模型经常将奶蛙改画成写实蛤蟆脸或改变身体姿势与背景栏杆；LoRA 能稳定保持脸型、陶土等材质与场景，仅修改面部和手部动作。
- **已知局限**：① 当指令动作与原图手持道具冲突时（如持剑 vs 双手捂肚子），道具可能丢失；② 复杂服装肩章等细小纹理可能被轻微平滑；③ 仅可靠覆盖训练过的 6 类动作表情，不支持组合编辑。
        """
    )

    def update_single(edit_key: str, sample_id: str):
        return process("single", edit_key=edit_key, sample_id=sample_id)

    def update_step(step: int):
        return process("validation_grid", step=int(step))

    edit_selector.change(
        update_single,
        inputs=[edit_selector, char_selector],
        outputs=[r_src, r_gt, r_base, r_lora, group_grid, detail_md],
        queue=False,
        api_name="browse_report_sample",
    )
    char_selector.change(
        update_single,
        inputs=[edit_selector, char_selector],
        outputs=[r_src, r_gt, r_base, r_lora, group_grid, detail_md],
        queue=False,
        api_name=False,
    )
    step_slider.change(
        update_step,
        inputs=[step_slider],
        outputs=[val_grid_img, step_md],
        queue=False,
        api_name="browse_validation_step",
    )

    return {}


# ---------------------------------------------------------------------------
# Tab 5: 图像预处理与表情包配字工具箱（100% 本地 CPU 实时运行）
# ---------------------------------------------------------------------------
def create_demo_image_toolkit(process: Callable[..., Any]) -> dict[str, Any]:
    default_img = _default_sample_image()

    gr.Markdown("## 模块五：奶蛙图像预处理与表情包配字工具箱（本地实时处理）")
    gr.Markdown(
        "纯本地 NumPy / OpenCV / Pillow 图像处理工具，无需 GPU："
        "一方面提供与训练分布完全一致的**白底正方形标准化预处理**（兼容透明通道 PNG 与自动去边），"
        "另一方面支持为生成的奶蛙结果添加**中英文表情包配字**并导出标准微信/通用表情 PNG。"
    )

    with gr.Tabs():
        with gr.TabItem("1. 白底正方形标准化（to_square）"):
            with gr.Row():
                with gr.Column():
                    prep_input = gr.Image(
                        value=default_img,
                        sources=["upload", "webcam", "clipboard"],
                        type="numpy",
                        image_mode="RGBA",
                        format="png",
                        label="待预处理图像（支持任意长宽比及透明背景 PNG）",
                        height=300,
                    )
                    prep_res = gr.Radio(choices=list(SUPPORTED_RESOLUTIONS), value=768, label="目标正方形边长")
                    prep_pad = gr.Slider(0.0, 0.30, value=0.05, step=0.01, label="四周留白比例")
                    prep_bg = gr.Dropdown(
                        choices=list(BG_COLOR_MAP.keys()),
                        value=next(iter(BG_COLOR_MAP)),
                        label="背景画布填充色",
                    )
                    prep_trim = gr.Checkbox(
                        value=False,
                        label="先自动裁切多余纯色外边框，再居中缩放",
                    )
                    prep_btn = gr.Button("执行白底正方形标准化", variant="primary")
                with gr.Column():
                    prep_output = gr.Image(
                        type="numpy",
                        format="png",
                        label="标准化结果（可直接送入模型）",
                        interactive=False,
                        height=330,
                    )
                    send_to_edit_btn = gr.Button("发送到「模块一 · 单图表情编辑」", variant="secondary")
                    prep_info = gr.Markdown("点击左侧按钮预览与 `lora/infer.py` 一致的 `to_square` 标准化效果。")

            prep_btn.click(
                lambda im, res, pad, bg, trim: process(
                    "preprocess",
                    im,
                    resolution=int(res),
                    padding_ratio=float(pad),
                    bg_choice=bg,
                    auto_trim=bool(trim),
                ),
                inputs=[prep_input, prep_res, prep_pad, prep_bg, prep_trim],
                outputs=[prep_output, prep_info],
                api_name="preprocess_to_square",
            )

        with gr.TabItem("2. 表情包配字与规格导出"):
            with gr.Row():
                with gr.Column():
                    cap_input = gr.Image(
                        value=default_img,
                        sources=["upload", "webcam", "clipboard"],
                        type="numpy",
                        format="png",
                        label="表情包底图（也可由模块一直接发送过来）",
                        height=280,
                    )
                    top_text = gr.Textbox(value="", label="顶部配字（可选，支持换行）", placeholder="例如：真的假的？")
                    bottom_text = gr.Textbox(
                        value="哈哈哈哈哈哈",
                        label="底部配字（可选，支持换行）",
                        placeholder="例如：笑不活了 / 我裂开了 / 拿你没办法",
                    )
                    with gr.Row():
                        font_size = gr.Slider(24, 96, value=56, step=2, label="基准字号（按 512px 缩放）")
                        stroke_width = gr.Slider(0, 10, value=4, step=1, label="描边粗细")
                    with gr.Row():
                        style_choice = gr.Dropdown(
                            choices=list(TEXT_STYLE_MAP.keys()),
                            value=next(iter(TEXT_STYLE_MAP)),
                            label="字体配色方案",
                        )
                        export_size = gr.Radio(
                            choices=[("240×240 微信表情", 240), ("512×512 通用高清", 512), ("768×768 模型原尺寸", 768)],
                            value=512,
                            label="导出规格",
                        )
                    cap_btn = gr.Button("渲染表情包配字并导出 PNG", variant="primary")
                with gr.Column():
                    cap_output = gr.Image(
                        type="numpy",
                        format="png",
                        label="配字预览结果",
                        interactive=False,
                        height=330,
                    )
                    cap_file = gr.File(label="下载无损 PNG 表情包", interactive=False)
                    cap_info = gr.Markdown("输入配字后点击 **「渲染表情包配字并导出 PNG」**。")

            cap_btn.click(
                lambda im, top, bot, fsize, style, sw, esize: process(
                    "caption",
                    im,
                    top_text=top,
                    bottom_text=bot,
                    font_size=int(fsize),
                    style_choice=style,
                    stroke_width=int(sw),
                    export_size=int(esize),
                ),
                inputs=[cap_input, top_text, bottom_text, font_size, style_choice, stroke_width, export_size],
                outputs=[cap_output, cap_file, cap_info],
                api_name="render_sticker_caption",
            )

    return {
        "prep_output": prep_output,
        "send_to_edit_btn": send_to_edit_btn,
        "cap_input": cap_input,
    }
