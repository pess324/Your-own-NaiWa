# -*- coding: utf-8 -*-
"""Your-own-NaiWa 网页展示系统的核心处理函数（与 UI 解耦）。

参考 Wang-Zekai/PKU-image-processing-2026fall 的 ``functions.py`` 结构，
每个功能模块对应独立的处理函数，通过 ``model_interface.get_active_backend()``
调用底层模型接口，并在本地完成图像预处理、差异热力图分析、报告可视化与表情包打包。
"""

from __future__ import annotations

import io
import json
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

from model_interface import (
    CANONICAL_PROMPTS,
    CHECKPOINT_OPTIONS,
    EDIT_KEYS,
    EDIT_LABELS,
    REPORT_DIR,
    SAMPLE_CHARACTERS,
    SINGLES_DIR,
    EditRequest,
    _load_cjk_font,
    ensure_rgb,
    get_active_backend,
    resolve_prompt,
    to_square,
)

# ---------------------------------------------------------------------------
# 内部图像分析与辅助工具
# ---------------------------------------------------------------------------
VALIDATION_STEPS: tuple[int, ...] = (0, 500, 1000, 1500, 2000)

LOSS_METRICS: dict[int, dict[str, str]] = {
    0: {"label": "原模型（第 0 步，无 LoRA）", "val_loss": "0.2778", "test_loss": "0.3128", "delta": "—"},
    500: {"label": "checkpoint-500", "val_loss": "0.2510", "test_loss": "0.2787", "delta": "−10.9%"},
    1000: {"label": "checkpoint-1000", "val_loss": "0.2477", "test_loss": "0.2754", "delta": "−11.9%"},
    1500: {"label": "checkpoint-1500（次优）", "val_loss": "0.2475", "test_loss": "0.2752", "delta": "−12.0%"},
    2000: {"label": "checkpoint-2000（最优 · 推荐）", "val_loss": "0.2463", "test_loss": "0.2745", "delta": "−12.2%"},
}

BG_COLOR_MAP: dict[str, tuple[int, int, int]] = {
    "纯白 (#FFFFFF · 推荐)": (255, 255, 255),
    "浅灰 (#F8FAFC)": (248, 250, 252),
    "暖米白 (#FFFBEB)": (255, 251, 235),
}

TEXT_STYLE_MAP: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "白字黑描边（经典表情包）": ((255, 255, 255), (15, 23, 42)),
    "黑字白描边（清晰简约）": ((15, 23, 42), (255, 255, 255)),
    "亮黄黑描边（醒目强调）": ((253, 224, 71), (15, 23, 42)),
    "翠绿白描边（奶蛙主题）": ((22, 163, 74), (255, 255, 255)),
}


def _pil_to_np(image: Image.Image) -> np.ndarray:
    return np.asarray(ensure_rgb(image), dtype=np.uint8)


def _read_rgb_np(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_sample_gallery() -> tuple[list[tuple[str, str]], list[str]]:
    """返回内置测试集奶蛙样例的 (路径, 标题) 列表与对应的 sample_id 列表。"""
    gallery: list[tuple[str, str]] = []
    sample_ids: list[str] = []
    for sid, meta in SAMPLE_CHARACTERS.items():
        path = SINGLES_DIR / f"01-laugh__{sid}__src.jpg"
        if path.is_file():
            gallery.append((str(path), f"{meta['title']} ({meta['family']})"))
            sample_ids.append(sid)
    return gallery, sample_ids


def load_sample_image(sample_id: str) -> np.ndarray | None:
    path = SINGLES_DIR / f"01-laugh__{sample_id}__src.jpg"
    return _read_rgb_np(path)


def compute_diff_heatmap(img_a: Image.Image | np.ndarray, img_b: Image.Image | np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """计算两张 RGB 图像的像素级差异热力图与定量指标（L1 均值、最大差值、显著变化占比）。"""
    a = _pil_to_np(ensure_rgb(img_a))
    b_pil = ensure_rgb(img_b)
    if b_pil.size != (a.shape[1], a.shape[0]):
        b_pil = b_pil.resize((a.shape[1], a.shape[0]), Image.LANCZOS)
    b = np.asarray(b_pil, dtype=np.uint8)

    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    per_pixel = diff.mean(axis=-1)  # 0~255
    mae = float(per_pixel.mean())
    max_diff = float(per_pixel.max())
    changed_ratio = float((per_pixel > 15.0).mean() * 100.0)
    mse = float(np.mean(diff ** 2))
    psnr = float("inf") if mse < 1e-9 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))

    # 增强热力图归一化（避免全零除零）
    scale = max(float(np.percentile(per_pixel, 99.0)), 1.0)
    norm = np.clip(per_pixel / scale * 255.0, 0, 255).astype(np.uint8)
    bgr_map = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    rgb_map = cv2.cvtColor(bgr_map, cv2.COLOR_BGR2RGB)
    return rgb_map, {
        "mae": mae,
        "max_diff": max_diff,
        "changed_ratio": changed_ratio,
        "psnr": psnr,
    }


def make_contact_sheet(
    items: list[tuple[str, str, Image.Image]],
    tile_size: int = 384,
    cols: int = 3,
) -> Image.Image:
    """将多张表情结果拼接为带中文标注的网格总览图。"""
    n = len(items)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    label_h = 40
    pad = 14
    cell_w = tile_size + pad
    cell_h = tile_size + label_h + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = _load_cjk_font(20)

    for idx, (key, label, img) in enumerate(items):
        r, c = divmod(idx, cols)
        x = pad + c * cell_w
        y = pad + r * cell_h
        tile = ensure_rgb(img).resize((tile_size, tile_size), Image.LANCZOS)
        canvas.paste(tile, (x, y))
        draw.rectangle([(x, y), (x + tile_size, y + tile_size)], outline=(203, 213, 225), width=2)
        caption = f"{label} ({key})"
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw = bbox[2] - bbox[0]
        tx = x + max(0, (tile_size - tw) // 2)
        draw.text((tx, y + tile_size + 8), caption, fill=(30, 41, 59), font=font)

    return canvas


def get_backend_status_markdown() -> str:
    """获取当前后端状态横幅文案，用于页面顶部与状态刷新按钮。"""
    status = get_active_backend().health_check()
    if status.is_mock:
        badge = "🟡 接口预留 · Mock 演示模式（未部署 GPU 模型）"
    elif status.ready:
        badge = f"🟢 已接入真实推理后端（{status.backend_name}）"
    else:
        badge = f"🔴 后端未就绪（{status.backend_name}）"
    return (
        f"**当前服务状态**：{badge}  \n"
        f"- **基座模型**：`{status.model_id}` ｜ **LoRA**：`{status.lora_id}` ｜ **设备**：`{status.device}`  \n"
        f"- **说明**：{status.details}"
    )


# ---------------------------------------------------------------------------
# Tab 1: 单图表情编辑
# ---------------------------------------------------------------------------
def function_single_edit(
    input_image: np.ndarray | Image.Image | None,
    edit_key: str,
    custom_prompt: str = "",
    checkpoint: str = "checkpoint-2000",
    lora_scale: float = 1.0,
    steps: int = 50,
    guidance_scale: float = 4.0,
    resolution: int = 768,
    seed: int = 0,
    preprocess_square: bool = True,
    padding_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """执行单张奶蛙图像的指令编辑，返回（预处理输入图, 编辑结果图, 差异热力图, 运行报告）。"""
    try:
        if input_image is None:
            raise ValueError("请先从上方样例中选择或上传一张奶蛙图片。")
        prompt, resolved_key = resolve_prompt(edit_key, custom_prompt)
        use_lora = checkpoint != "base" and float(lora_scale) > 0.0

        req = EditRequest(
            image=ensure_rgb(input_image),
            prompt=prompt,
            edit_key=resolved_key,
            seed=int(seed),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            lora_scale=float(lora_scale),
            resolution=int(resolution),
            checkpoint=checkpoint,
            use_lora=use_lora,
            preprocess_square=bool(preprocess_square),
            padding_ratio=float(padding_ratio),
        )
        res = get_active_backend().edit_image(req)
        diff_map, metrics = compute_diff_heatmap(res.preprocessed_input, res.image)

        mode_banner = (
            "> **提示**：当前为 **Mock 演示模式**（未部署真实模型）。"
            + (
                "本次命中了内置测试集样例，已展示 `report/comparisons/singles/` 中的真实预计算生成结果。"
                if res.metadata.get("source") == "precomputed_test_sample"
                else "本次为自定义图片/指令的占位预览，接入真实模型后将输出 FLUX.2-klein + LoRA 推理图像。"
            )
            if res.is_mock
            else "> **状态**：已通过真实模型后端完成推理。"
        )
        psnr_text = "∞" if math.isinf(metrics["psnr"]) else f"{metrics['psnr']:.2f} dB"
        label = EDIT_LABELS.get(resolved_key or "", "自定义指令")
        report_md = "\n".join(
            [
                mode_banner,
                "",
                "| 项目 | 数值 |",
                "| --- | --- |",
                f"| 后端实现 | `{res.backend_name}` |",
                f"| 目标表情 / 权重 | {label} / `{CHECKPOINT_OPTIONS.get(checkpoint, checkpoint)}` |",
                f"| 推理参数 | `resolution={resolution}`, `steps={steps}`, `CFG={guidance_scale:g}`, `lora_scale={lora_scale:g}`, `seed={res.seed}` |",
                f"| 像素变化统计（相对预处理原图） | MAE `{metrics['mae']:.2f}` / 255，显著变化区域占比 `{metrics['changed_ratio']:.1f}%`，PSNR `{psnr_text}` |",
                f"| 耗时 | `{res.elapsed_seconds:.3f} s` |",
                "",
                f"**实际传入模型的指令**：{res.prompt_used}",
            ]
        )
        return _pil_to_np(res.preprocessed_input), _pil_to_np(res.image), diff_map, report_md
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------------------------
# Tab 2: 一键生成六连表情包
# ---------------------------------------------------------------------------
def function_sticker_pack(
    input_image: np.ndarray | Image.Image | None,
    selected_edits: list[str],
    checkpoint: str = "checkpoint-2000",
    lora_scale: float = 1.0,
    steps: int = 50,
    guidance_scale: float = 4.0,
    resolution: int = 768,
    seed: int = 0,
    preprocess_square: bool = True,
    padding_ratio: float = 0.0,
) -> tuple[list[tuple[np.ndarray, str]], np.ndarray, str, str]:
    """批量生成勾选的多款奶蛙表情，返回（画廊列表, 拼图总览, ZIP 下载路径, 状态说明）。"""
    try:
        if input_image is None:
            raise ValueError("请先选择或上传一张奶蛙底图。")
        if not selected_edits:
            raise ValueError("请至少勾选 1 种要生成的表情。")

        # 保持标准顺序
        ordered_keys = [k for k in EDIT_KEYS if k in selected_edits]
        pack = get_active_backend().generate_pack(
            image=ensure_rgb(input_image),
            edit_keys=ordered_keys,
            seed=int(seed),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            lora_scale=float(lora_scale),
            resolution=int(resolution),
            checkpoint=checkpoint,
            preprocess_square=bool(preprocess_square),
            padding_ratio=float(padding_ratio),
        )

        gallery_items = [(_pil_to_np(im), f"{label} ({key})") for key, label, im in pack.items]
        sheet = make_contact_sheet(pack.items, tile_size=384, cols=3)

        # 生成可下载 ZIP 表情包（含各表情 PNG、拼图总览、manifest.json）
        tmp = tempfile.NamedTemporaryFile(prefix="naiwa_sticker_pack_", suffix=".zip", delete=False)
        zip_path = tmp.name
        tmp.close()

        manifest = {
            "backend": pack.backend_name,
            "is_mock": pack.is_mock,
            "checkpoint": checkpoint,
            "lora_scale": float(lora_scale),
            "steps": int(steps),
            "guidance_scale": float(guidance_scale),
            "resolution": int(resolution),
            "seed": int(seed),
            "items": [
                {"edit_key": key, "label": label, "filename": f"{key}_{label}.png", "prompt": CANONICAL_PROMPTS[key]}
                for key, label, _ in pack.items
            ],
        }
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key, label, im in pack.items:
                buf = io.BytesIO()
                ensure_rgb(im).save(buf, format="PNG")
                zf.writestr(f"{key}_{label}.png", buf.getvalue())
            sheet_buf = io.BytesIO()
            sheet.save(sheet_buf, format="PNG")
            zf.writestr("contact_sheet.png", sheet_buf.getvalue())
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))

        status_md = (
            f"已完成 **{len(pack.items)}** 张表情生成（后端：`{pack.backend_name}`，"
            f"总耗时 `{pack.elapsed_seconds:.3f} s`，分辨率 `{resolution}×{resolution}`）。"
            + ("（当前为 Mock 演示模式；内置样例将自动展示测试集真实 LoRA 结果。）" if pack.is_mock else "")
        )
        return gallery_items, _pil_to_np(sheet), zip_path, status_md
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------------------------
# Tab 3: 基座模型 vs LoRA 同种子对比
# ---------------------------------------------------------------------------
def function_ab_compare(
    input_image: np.ndarray | Image.Image | None,
    edit_key: str,
    custom_prompt: str = "",
    checkpoint: str = "checkpoint-2000",
    lora_scale: float = 1.0,
    steps: int = 50,
    guidance_scale: float = 4.0,
    resolution: int = 768,
    seed: int = 0,
    preprocess_square: bool = True,
    padding_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """同随机种子对比 Base 与 LoRA 输出，返回（原图, Base图, LoRA图, 差异热力图, 对比分析）。"""
    try:
        if input_image is None:
            raise ValueError("请先选择或上传一张奶蛙图片。")
        prompt, resolved_key = resolve_prompt(edit_key, custom_prompt)
        effective_ckpt = "checkpoint-2000" if checkpoint == "base" else checkpoint
        req = EditRequest(
            image=ensure_rgb(input_image),
            prompt=prompt,
            edit_key=resolved_key,
            seed=int(seed),
            steps=int(steps),
            guidance_scale=float(guidance_scale),
            lora_scale=float(lora_scale) if float(lora_scale) > 0 else 1.0,
            resolution=int(resolution),
            checkpoint=effective_ckpt,
            use_lora=True,
            preprocess_square=bool(preprocess_square),
            padding_ratio=float(padding_ratio),
        )
        res = get_active_backend().compare_base_vs_lora(req)
        ab_heatmap, ab_stats = compute_diff_heatmap(res.base_image, res.lora_image)
        _, base_src_stats = compute_diff_heatmap(res.preprocessed_input, res.base_image)
        _, lora_src_stats = compute_diff_heatmap(res.preprocessed_input, res.lora_image)

        summary_md = "\n".join(
            [
                f"### 同种子 A/B 对比结果（`seed={res.seed}`, `{resolution}×{resolution}`, `steps={steps}`, `CFG={guidance_scale:g}`）",
                "",
                "| 对比维度 | 平均像素差 MAE (0~255) | 显著变化区域占比 (>15) | 最大通道差 |",
                "| --- | ---: | ---: | ---: |",
                f"| 原模型（无 LoRA） vs 原图 | {base_src_stats['mae']:.2f} | {base_src_stats['changed_ratio']:.1f}% | {base_src_stats['max_diff']:.1f} |",
                f"| LoRA（`{effective_ckpt}`, scale={req.lora_scale:g}） vs 原图 | {lora_src_stats['mae']:.2f} | {lora_src_stats['changed_ratio']:.1f}% | {lora_src_stats['max_diff']:.1f} |",
                f"| **LoRA vs 原模型（右侧热力图）** | **{ab_stats['mae']:.2f}** | **{ab_stats['changed_ratio']:.1f}%** | **{ab_stats['max_diff']:.1f}** |",
                "",
                f"- **后端**：`{res.backend_name}` ｜ **总耗时**：`{res.elapsed_seconds:.3f} s`",
                "- **观察要点**：原模型常出现角色变形、姿势/背景漂移或过度夸张；LoRA 更倾向于只修改面部与手部动作，保持角色本体、材质与场景一致。",
            ]
        )
        return (
            _pil_to_np(res.preprocessed_input),
            _pil_to_np(res.base_image),
            _pil_to_np(res.lora_image),
            ab_heatmap,
            summary_md,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------------------------
# Tab 4: 实验结果与训练报告浏览（完全基于仓库 report/ 静态资产）
# ---------------------------------------------------------------------------
def function_report_browser(
    action: str,
    edit_key: str = "01-laugh",
    sample_id: str = "frog_057_p029_s01",
    step: int = 2000,
) -> Any:
    """读取 report/ 目录下的真实测试集对比图、验证集演进图与 Loss 曲线。"""
    try:
        if action == "single":
            prefix = f"{edit_key}__{sample_id}"
            src = _read_rgb_np(SINGLES_DIR / f"{prefix}__src.jpg")
            gt = _read_rgb_np(SINGLES_DIR / f"{prefix}__gt.jpg")
            base = _read_rgb_np(SINGLES_DIR / f"{prefix}__base.jpg")
            lora = _read_rgb_np(SINGLES_DIR / f"{prefix}__lora.jpg")
            group_grid = _read_rgb_np(REPORT_DIR / "comparisons" / f"compare_{edit_key}.jpg")

            char_meta = SAMPLE_CHARACTERS.get(sample_id, {"title": sample_id, "family": "-", "description": ""})
            label = EDIT_LABELS.get(edit_key, edit_key)
            prompt = CANONICAL_PROMPTS.get(edit_key, "")

            metrics_line = ""
            if src is not None and gt is not None and base is not None and lora is not None:
                _, base_gt = compute_diff_heatmap(gt, base)
                _, lora_gt = compute_diff_heatmap(gt, lora)
                metrics_line = (
                    f"- **相对数据集目标图（GT）像素 MAE**：原模型 `{base_gt['mae']:.2f}` vs "
                    f"LoRA `{lora_gt['mae']:.2f}`（数值仅作像素级参考，主观一致性请结合四图对比）"
                )

            detail_md = "\n".join(
                [
                    f"#### {char_meta['title']}（`{sample_id}`） × {label}（`{edit_key}`）",
                    f"- **角色特点**：{char_meta['description']}",
                    f"- **标准指令**：{prompt}",
                    metrics_line,
                ]
            )
            return src, gt, base, lora, group_grid, detail_md

        if action == "validation_grid":
            step_int = int(step)
            if step_int not in VALIDATION_STEPS:
                step_int = min(VALIDATION_STEPS, key=lambda s: abs(s - step_int))
            grid = _read_rgb_np(REPORT_DIR / "validation_grids" / f"step_{step_int:06d}.jpg")
            info = LOSS_METRICS[step_int]
            md = (
                f"**当前展示**：{info['label']}（`step_{step_int:06d}.jpg`）  \n"
                f"- 验证集 loss（24 对固定噪声）：**{info['val_loss']}** ｜ "
                f"测试集 loss（108 对未见角色）：**{info['test_loss']}**（相对原模型 `{info['delta']}`）  \n"
                "- 每行三列依次为：**原图 → 数据集目标图 → 当前步数模型输出**。"
            )
            return grid, md

        if action == "figures":
            fig1 = _read_rgb_np(REPORT_DIR / "figures" / "fig1_train_loss.png")
            fig2 = _read_rgb_np(REPORT_DIR / "figures" / "fig2_val_loss.png")
            fig3 = _read_rgb_np(REPORT_DIR / "figures" / "fig3_test_loss.png")
            overview = _read_rgb_np(REPORT_DIR / "comparisons" / "compare_overview.jpg")
            return fig1, fig2, fig3, overview

        raise ValueError(f"未知的报告浏览操作: {action}")
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


# ---------------------------------------------------------------------------
# Tab 5: 奶蛙图像预处理与表情包配字工具箱（纯本地 OpenCV / Pillow，无需 GPU）
# ---------------------------------------------------------------------------
def _trim_uniform_border(rgb: Image.Image, tolerance: int = 12) -> Image.Image:
    """自动裁切四周近似纯色留白，方便居中重排。"""
    arr = np.asarray(rgb, dtype=np.int16)
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]], dtype=np.int16)
    bg = np.median(corners, axis=0)
    dist = np.max(np.abs(arr - bg[None, None, :]), axis=-1)
    mask = dist > tolerance
    ys, xs = np.nonzero(mask)
    if len(xs) == 0 or len(ys) == 0:
        return rgb
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    return rgb.crop((left, top, right, bottom))


def function_image_toolkit(
    action: str,
    input_image: np.ndarray | Image.Image | None,
    resolution: int = 768,
    padding_ratio: float = 0.05,
    bg_choice: str = "纯白 (#FFFFFF · 推荐)",
    auto_trim: bool = False,
    top_text: str = "",
    bottom_text: str = "",
    font_size: int = 56,
    style_choice: str = "白字黑描边（经典表情包）",
    stroke_width: int = 4,
    export_size: int = 512,
) -> Any:
    """本地图像处理工具箱：白底正方形标准化预处理 + 表情包配字导出。"""
    try:
        if input_image is None:
            raise ValueError("请先上传或选择一张图片。")

        if action == "preprocess":
            bg_color = BG_COLOR_MAP.get(bg_choice, (255, 255, 255))
            rgb = ensure_rgb(input_image, bg_color=bg_color)
            orig_w, orig_h = rgb.size
            working = _trim_uniform_border(rgb) if auto_trim else rgb
            trimmed_w, trimmed_h = working.size
            processed = to_square(working, size=int(resolution), padding_ratio=float(padding_ratio), bg_color=bg_color)

            # 统计非背景像素占比，提示角色是否居中/尺寸合适
            arr = np.asarray(processed, dtype=np.int16)
            bg_arr = np.array(bg_color, dtype=np.int16)
            fg_ratio = float((np.max(np.abs(arr - bg_arr[None, None, :]), axis=-1) > 15).mean() * 100.0)

            info_md = "\n".join(
                [
                    "### 标准化预处理摘要",
                    f"- **原始尺寸**：`{orig_w}×{orig_h}`"
                    + (f" → 自动去边后 `{trimmed_w}×{trimmed_h}`" if auto_trim else ""),
                    f"- **输出尺寸**：`{resolution}×{resolution}` RGB（居中缩放，留白比例 `{padding_ratio:.0%}`）",
                    f"- **主体前景占比**：约 `{fg_ratio:.1f}%`（建议 25%～75%，白底单主体居中效果最稳定）",
                    "- 点击下方 **「发送到单图编辑」** 可直接将该标准化图像送入 Tab 1。",
                ]
            )
            return _pil_to_np(processed), info_md

        if action == "caption":
            rgb = ensure_rgb(input_image)
            target_size = int(export_size)
            canvas = to_square(rgb, size=target_size, padding_ratio=0.0)
            draw = ImageDraw.Draw(canvas)
            fill_rgb, stroke_rgb = TEXT_STYLE_MAP.get(style_choice, ((255, 255, 255), (15, 23, 42)))

            # 按导出边长等比缩放字号，保证 240 / 512 / 768 视觉比例协调
            scaled_font = max(14, round(int(font_size) * (target_size / 512.0)))
            scaled_stroke = max(0, round(int(stroke_width) * (target_size / 512.0)))
            font = _load_cjk_font(scaled_font)

            def draw_centered_text(text: str, is_top: bool) -> None:
                cleaned = text.strip()
                if not cleaned:
                    return
                bbox = draw.multiline_textbbox((0, 0), cleaned, font=font, stroke_width=scaled_stroke, align="center")
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x = max(8, (target_size - tw) // 2)
                margin = max(12, target_size // 28)
                y = margin if is_top else max(8, target_size - th - margin)
                draw.multiline_text(
                    (x, y),
                    cleaned,
                    fill=fill_rgb,
                    font=font,
                    align="center",
                    stroke_width=scaled_stroke,
                    stroke_fill=stroke_rgb,
                )

            draw_centered_text(top_text, is_top=True)
            draw_centered_text(bottom_text, is_top=False)

            tmp = tempfile.NamedTemporaryFile(prefix="naiwa_sticker_", suffix=".png", delete=False)
            out_path = tmp.name
            tmp.close()
            canvas.save(out_path, format="PNG")

            info_md = (
                f"已导出无损 PNG 表情包：**{target_size}×{target_size}**"
                + ("（符合微信表情 240×240 规格）" if target_size == 240 else "")
                + "。"
            )
            return _pil_to_np(canvas), out_path, info_md

        raise ValueError(f"未知的工具箱操作: {action}")
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
