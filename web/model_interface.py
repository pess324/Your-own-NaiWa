# -*- coding: utf-8 -*-
"""Your-own-NaiWa 模型推理抽象接口与多后端适配器。

本模块负责将 Gradio 前端展示层与底层 FLUX.2-klein-base-4B + LoRA 模型完全解耦：
- 默认使用 ``MockNaiWaBackend``（零 GPU / 零 PyTorch 依赖），可在本地 CPU 环境下完整演示与测试全部界面、预处理、批量导出和 API 契约；
- 保留 ``LocalDiffusersBackend``（单机 GPU 直连适配器）与 ``RemoteHTTPBackend``（远程 GPU 推理服务 HTTP 客户端）；
- 支持通过继承 ``NaiWaModelBackend`` 并调用 ``set_active_backend(...)`` 或 ``register_backend(...)`` 自由接入自定义推理后端。

环境变量（在部署阶段切换后端时使用）：
- ``NAIWA_BACKEND``: ``mock``（默认）| ``local`` | ``remote``
- ``NAIWA_BASE_MODEL``: 基座模型 ID 或本地路径，默认 ``black-forest-labs/FLUX.2-klein-base-4B``
- ``NAIWA_LORA_MODEL``: LoRA 仓库 ID 或本地路径，默认 ``ledeix/naiwa-flux2-klein-lora``
- ``NAIWA_MERGED_MODEL``: 合并后模型路径（可选，参见 HF 模型说明页第 6 节）
- ``NAIWA_LOW_VRAM``: ``1`` / ``true`` 时启用 ``enable_model_cpu_offload()``（约 12GB 显存可用）
- ``NAIWA_DEVICE``: 推理设备，默认 ``cuda``
- ``NAIWA_API_URL``: ``remote`` 模式下的推理服务地址，例如 ``http://127.0.0.1:8000``
- ``NAIWA_API_KEY``: ``remote`` 模式下的可选 Bearer Token
- ``NAIWA_API_TIMEOUT``: ``remote`` 模式请求超时秒数，默认 ``180``
"""

from __future__ import annotations

import base64
import io
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# 路径与常量（优先复用 ../lora/naiwa_data.py，缺失时自动回退到内置副本）
# ---------------------------------------------------------------------------
WEB_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEB_DIR.parent
LORA_DIR = REPO_ROOT / "lora"
REPORT_DIR = REPO_ROOT / "report"
SINGLES_DIR = REPORT_DIR / "comparisons" / "singles"

_FALLBACK_CANONICAL_PROMPTS: dict[str, str] = {
    "01-laugh": "让图中的奶蛙双手捂住肚子，上半身微微前倾，嘴巴大张，嘴角高高扬起。原图中露出的眼睛完全笑闭，弯成向上的弧线，表现出笑得停不下来的样子。眼角和脸颊保持干爽。",
    "02-happy-tears": "让图中的奶蛙笑出眼泪。嘴巴张开，嘴角明显上扬，脸颊抬起，露出的眼睛笑得眯成细缝。从可见的眼角流出几滴泪珠，沿着鼓起的脸颊滑落。泪珠只出现在露出的眼角和脸颊皮肤上。",
    "03-sad-tears": "让图中的奶蛙略微低头，视线下垂，嘴角明显向下弯，嘴巴微张，神情委屈低落。露出的眼眶含泪，泪水从可见的眼角沿脸颊向下流。",
    "04-thinking": "让图中的奶蛙用一只手轻轻扶住侧额，头略微向扶头的一侧倾斜，视线看向斜下方，嘴巴自然闭合。神情专注，像是在认真琢磨一件事。眼角和脸颊保持干爽。",
    "05-speechless": "让图中的奶蛙上眼睑半垂，眼珠微微偏向一侧，嘴巴闭合并抿成一条平直的线。整体表情平静，带一点拿对方没办法的感觉。眼角和脸颊保持干爽。",
    "06-surprised": "让图中的奶蛙双手抬起贴在头部两侧，手肘向外。露出的眼睛睁圆，目光看向前方，嘴巴张成明显的圆形，表现出难以置信的惊讶。眼角和脸颊保持干爽。",
}

_FALLBACK_EDIT_LABELS: dict[str, str] = {
    "01-laugh": "捧腹大笑",
    "02-happy-tears": "笑到流泪",
    "03-sad-tears": "伤心哭泣",
    "04-thinking": "扶头沉思",
    "05-speechless": "无语",
    "06-surprised": "抱头惊讶",
}

_FALLBACK_PROMPT_VARIANTS: dict[str, list[str]] = {
    "01-laugh": [
        "让奶蛙捧腹大笑",
        "让图中的奶蛙捂着肚子哈哈大笑",
        "让它笑得停不下来，双手抱着肚子",
        "奶蛙双手捂住肚子，张大嘴巴开怀大笑，眼睛笑成弯弯的弧线，没有眼泪",
        "把奶蛙改成笑得前仰后合、双手捂肚子的样子",
        "Make the frog laugh out loud, holding its belly with both hands, eyes closed in happy arcs.",
    ],
    "02-happy-tears": [
        "让奶蛙笑出眼泪",
        "让图中的奶蛙笑到流泪",
        "让它笑哭",
        "奶蛙张嘴大笑，眼睛眯成一条缝，开心得流下几滴眼泪",
        "把奶蛙改成笑得眯起眼睛、眼角挂着泪珠的样子",
        "Make the frog laugh so hard that a few tears roll down its cheeks.",
    ],
    "03-sad-tears": [
        "让奶蛙伤心地哭泣",
        "让图中的奶蛙委屈地哭起来",
        "让它哭",
        "奶蛙低着头，嘴角向下弯，眼泪顺着脸颊往下流，看起来非常难过",
        "把奶蛙改成眼含泪水、神情委屈低落的样子",
        "Make the frog cry sadly, head lowered, mouth turned down and tears running down its face.",
    ],
    "04-thinking": [
        "让奶蛙扶着头沉思",
        "让图中的奶蛙一只手扶住额头，认真思考",
        "让它陷入沉思",
        "奶蛙单手扶住侧额，歪着头看向斜下方，若有所思",
        "把奶蛙改成手扶额头、专注琢磨事情的思考姿势",
        "Make the frog rest one hand on its forehead and think deeply.",
    ],
    "05-speechless": [
        "让奶蛙露出无语的表情",
        "让图中的奶蛙一脸无语",
        "让它无语",
        "奶蛙眼皮半垂，眼神斜瞟向一边，嘴巴抿成一条直线",
        "把奶蛙改成拿对方没办法的无奈表情",
        "Make the frog look speechless and unimpressed, with half-closed eyelids and a flat mouth.",
    ],
    "06-surprised": [
        "让奶蛙抱头惊讶",
        "让图中的奶蛙双手抱头，非常震惊",
        "让它震惊",
        "奶蛙双手贴在头部两侧，眼睛睁圆，嘴巴张成圆形，一副难以置信的样子",
        "把奶蛙改成双手抱头、大吃一惊的样子",
        "Make the frog look shocked, with both hands on the sides of its head, eyes wide and mouth open in an O.",
    ],
}


def _load_prompt_constants() -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    if (LORA_DIR / "naiwa_data.py").is_file():
        lora_str = str(LORA_DIR)
        if lora_str not in sys.path:
            sys.path.insert(0, lora_str)
        try:
            import naiwa_data  # type: ignore

            return (
                dict(naiwa_data.CANONICAL_PROMPTS),
                dict(naiwa_data.EDIT_LABELS),
                {k: list(v) for k, v in naiwa_data.PROMPT_VARIANTS.items()},
            )
        except Exception:
            pass
    return (
        dict(_FALLBACK_CANONICAL_PROMPTS),
        dict(_FALLBACK_EDIT_LABELS),
        {k: list(v) for k, v in _FALLBACK_PROMPT_VARIANTS.items()},
    )


CANONICAL_PROMPTS, EDIT_LABELS, PROMPT_VARIANTS = _load_prompt_constants()
EDIT_KEYS: list[str] = sorted(CANONICAL_PROMPTS.keys())

DEFAULT_BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
DEFAULT_LORA_MODEL = "ledeix/naiwa-flux2-klein-lora"

CHECKPOINT_OPTIONS: dict[str, str] = {
    "checkpoint-2000": "checkpoint-2000（推荐 · 最优权重）",
    "checkpoint-1500": "checkpoint-1500（次优权重）",
    "base": "仅基座模型（不加载 LoRA）",
    "merged": "已合并权重（本地 merged 目录）",
}

SUPPORTED_RESOLUTIONS: tuple[int, ...] = (512, 768, 1024)

# 测试集中内置的 4 个未见角色样例（来自 report/comparisons/singles/）
SAMPLE_CHARACTERS: dict[str, dict[str, str]] = {
    "frog_057_p029_s01": {
        "title": "兵马俑奶蛙",
        "family": "p029_s01",
        "description": "陶土质感铠甲造型，用于检验特殊材质与细节保持能力。",
    },
    "frog_125_p113_s01": {
        "title": "盘腿比嘘奶蛙",
        "family": "p113_s01",
        "description": "盘腿坐姿、单指噤声手势，用于检验手部重绘与坐姿稳定度。",
    },
    "frog_130_p113_s06": {
        "title": "栏杆坐姿奶蛙",
        "family": "p113_s06",
        "description": "坐在深色金属栏杆上，用于检验前景/背景结构保持能力。",
    },
    "frog_184_p119_s06": {
        "title": "羽翼持剑奶蛙",
        "family": "p119_s06",
        "description": "带棕色羽翼并手持长剑，用于检验复杂道具与配件保留能力。",
    },
}


# ---------------------------------------------------------------------------
# 数据契约（前后端交互的稳定接口定义）
# ---------------------------------------------------------------------------
@dataclass
class EditRequest:
    """单次指令编辑请求契约。"""

    image: Image.Image
    prompt: str
    edit_key: str | None = None
    seed: int = 0
    steps: int = 50
    guidance_scale: float = 4.0
    lora_scale: float = 1.0
    resolution: int = 768
    checkpoint: str = "checkpoint-2000"
    use_lora: bool = True
    preprocess_square: bool = True
    padding_ratio: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class EditResult:
    """单次指令编辑返回结果。"""

    image: Image.Image
    preprocessed_input: Image.Image
    prompt_used: str
    seed: int
    elapsed_seconds: float
    backend_name: str
    is_mock: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompareResult:
    """基座模型 vs LoRA 同种子对比返回结果。"""

    preprocessed_input: Image.Image
    base_image: Image.Image
    lora_image: Image.Image
    prompt_used: str
    seed: int
    elapsed_seconds: float
    backend_name: str
    is_mock: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PackResult:
    """一键多表情批量生成返回结果。"""

    items: list[tuple[str, str, Image.Image]]  # [(edit_key, label, image), ...]
    preprocessed_input: Image.Image
    elapsed_seconds: float
    backend_name: str
    is_mock: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BackendStatus:
    """后端状态与健康检查信息。"""

    backend_name: str
    mode: str
    ready: bool
    is_mock: bool
    model_id: str
    lora_id: str
    device: str
    details: str


# ---------------------------------------------------------------------------
# 通用图像预处理与参数校验（与 lora/infer.py 与 HF 教程完全一致）
# ---------------------------------------------------------------------------
def ensure_rgb(image: Image.Image | np.ndarray, bg_color: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """将 PIL / NumPy 图像安全转换为白底 RGB PIL.Image（正确处理 RGBA 透明通道）。"""
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim == 2:
            pil = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            pil = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
        elif arr.ndim == 3 and arr.shape[2] == 3:
            pil = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        else:
            raise ValueError("输入图像必须为灰度、RGB 或 RGBA 格式。")
    elif isinstance(image, Image.Image):
        pil = image
    else:
        raise TypeError(f"不支持的图像类型: {type(image)!r}")

    if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
        rgba = pil.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg_color, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")
    return pil.convert("RGB")


def to_square(
    image: Image.Image | np.ndarray,
    size: int = 768,
    padding_ratio: float = 0.0,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """按长边等比缩放并居中贴到白底正方形画布上。

    与 ``lora/infer.py`` 及 Hugging Face 部署教程中的 ``to_square()`` 一致；
    额外支持 ``padding_ratio``（0.0~0.3）用于在四周留白，以及 RGBA 透明底转白底。
    """
    if size not in range(64, 2049):
        raise ValueError("目标分辨率必须在 64～2048 像素之间。")
    padding_ratio = float(padding_ratio)
    if not np.isfinite(padding_ratio) or not (0.0 <= padding_ratio <= 0.35):
        raise ValueError("留白比例 padding_ratio 必须在 0.0～0.35 之间。")

    rgb = ensure_rgb(image, bg_color=bg_color)
    if padding_ratio == 0.0 and rgb.size == (size, size):
        return rgb.copy()

    inner = max(1, round(size * (1.0 - 2.0 * padding_ratio)))
    scale = inner / max(rgb.width, rgb.height)
    new_w = max(1, round(rgb.width * scale))
    new_h = max(1, round(rgb.height * scale))
    resized = rgb.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), bg_color)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def resolve_prompt(edit_key: str | None, custom_prompt: str | None) -> tuple[str, str | None]:
    """解析最终指令：非空自定义指令优先，否则回退到预设标准指令。"""
    cleaned = (custom_prompt or "").strip()
    if cleaned:
        matched_key = _infer_edit_key_from_prompt(cleaned) or edit_key
        return cleaned, matched_key
    if edit_key and edit_key in CANONICAL_PROMPTS:
        return CANONICAL_PROMPTS[edit_key], edit_key
    raise ValueError("请选择一种预设表情，或输入非空的自定义编辑指令。")


def _infer_edit_key_from_prompt(prompt: str) -> str | None:
    text = prompt.strip()
    for key, canonical in CANONICAL_PROMPTS.items():
        if text == canonical:
            return key
    for key, variants in PROMPT_VARIANTS.items():
        if text in variants:
            return key
    return None


def validate_request(request: EditRequest) -> EditRequest:
    """统一校验编辑参数，保证 Mock / Local / Remote 三种后端行为一致。"""
    if request.image is None:
        raise ValueError("请先上传或选择一张奶蛙输入图片。")
    prompt = (request.prompt or "").strip()
    if not prompt:
        raise ValueError("编辑指令不能为空。")
    if request.resolution not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"分辨率必须为 {SUPPORTED_RESOLUTIONS} 之一，当前为 {request.resolution}。")
    if not (1 <= int(request.steps) <= 100):
        raise ValueError("推理步数 steps 必须在 1～100 之间（推荐 28～50）。")
    if not (0.5 <= float(request.guidance_scale) <= 15.0):
        raise ValueError("CFG 引导强度 guidance_scale 必须在 0.5～15.0 之间（推荐 3.0～5.0）。")
    if not (0.0 <= float(request.lora_scale) <= 2.0):
        raise ValueError("LoRA 强度 lora_scale 必须在 0.0～2.0 之间（推荐 0.5～1.0）。")
    seed = int(request.seed)
    if not (0 <= seed <= 2**32 - 1):
        raise ValueError("随机种子 seed 必须在 0～4294967295 之间。")
    if request.checkpoint not in CHECKPOINT_OPTIONS:
        raise ValueError(f"未知权重选项: {request.checkpoint}，可选: {list(CHECKPOINT_OPTIONS)}")

    request.prompt = prompt
    request.seed = seed
    request.steps = int(request.steps)
    request.guidance_scale = float(request.guidance_scale)
    request.lora_scale = float(request.lora_scale)
    return request


def encode_image_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    ensure_rgb(image).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image_base64(data: str) -> Image.Image:
    raw = base64.b64decode(data)
    with Image.open(io.BytesIO(raw)) as im:
        return im.convert("RGB")


def _load_cjk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 抽象后端基类
# ---------------------------------------------------------------------------
class NaiWaModelBackend(ABC):
    """奶蛙表情编辑模型推理后端抽象基类。

    自定义模型接入只需继承本类并实现 ``health_check`` 与 ``edit_image``；
    ``compare_base_vs_lora`` 与 ``generate_pack`` 已提供基于 ``edit_image`` 的默认实现，
    如有批处理或显存复用优化需求亦可覆写。
    """

    backend_name: str = "abstract"

    @abstractmethod
    def health_check(self) -> BackendStatus:
        """返回当前后端连接与模型就绪状态。"""

    @abstractmethod
    def edit_image(self, request: EditRequest) -> EditResult:
        """执行单张奶蛙图像指令编辑。"""

    def compare_base_vs_lora(self, request: EditRequest) -> CompareResult:
        """同种子对比基座模型（不启用 LoRA）与 LoRA 模型的输出。"""
        validate_request(request)
        t0 = time.perf_counter()

        base_req = EditRequest(
            image=request.image,
            prompt=request.prompt,
            edit_key=request.edit_key,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            lora_scale=0.0,
            resolution=request.resolution,
            checkpoint="base",
            use_lora=False,
            preprocess_square=request.preprocess_square,
            padding_ratio=request.padding_ratio,
            extra=dict(request.extra),
        )
        lora_req = EditRequest(
            image=request.image,
            prompt=request.prompt,
            edit_key=request.edit_key,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            lora_scale=request.lora_scale if request.lora_scale > 0 else 1.0,
            resolution=request.resolution,
            checkpoint="checkpoint-2000" if request.checkpoint == "base" else request.checkpoint,
            use_lora=True,
            preprocess_square=request.preprocess_square,
            padding_ratio=request.padding_ratio,
            extra=dict(request.extra),
        )
        base_res = self.edit_image(base_req)
        lora_res = self.edit_image(lora_req)
        elapsed = time.perf_counter() - t0
        return CompareResult(
            preprocessed_input=lora_res.preprocessed_input,
            base_image=base_res.image,
            lora_image=lora_res.image,
            prompt_used=lora_res.prompt_used,
            seed=request.seed,
            elapsed_seconds=elapsed,
            backend_name=self.backend_name,
            is_mock=lora_res.is_mock,
            metadata={
                "base_metadata": base_res.metadata,
                "lora_metadata": lora_res.metadata,
                "checkpoint": lora_req.checkpoint,
                "lora_scale": lora_req.lora_scale,
            },
        )

    def generate_pack(
        self,
        image: Image.Image,
        edit_keys: list[str],
        *,
        seed: int = 0,
        steps: int = 50,
        guidance_scale: float = 4.0,
        lora_scale: float = 1.0,
        resolution: int = 768,
        checkpoint: str = "checkpoint-2000",
        preprocess_square: bool = True,
        padding_ratio: float = 0.0,
    ) -> PackResult:
        """基于同一输入奶蛙图像，批量生成多个预设表情。"""
        if not edit_keys:
            raise ValueError("请至少勾选一种要生成的表情。")
        t0 = time.perf_counter()
        items: list[tuple[str, str, Image.Image]] = []
        preprocessed: Image.Image | None = None
        is_mock = False
        per_item_meta: list[dict[str, Any]] = []

        for key in edit_keys:
            if key not in CANONICAL_PROMPTS:
                raise ValueError(f"未知的预设表情类型: {key}")
            req = EditRequest(
                image=image,
                prompt=CANONICAL_PROMPTS[key],
                edit_key=key,
                seed=seed,
                steps=steps,
                guidance_scale=guidance_scale,
                lora_scale=lora_scale,
                resolution=resolution,
                checkpoint=checkpoint,
                use_lora=(checkpoint != "base" and lora_scale > 0),
                preprocess_square=preprocess_square,
                padding_ratio=padding_ratio,
            )
            res = self.edit_image(req)
            if preprocessed is None:
                preprocessed = res.preprocessed_input
            is_mock = is_mock or res.is_mock
            items.append((key, EDIT_LABELS.get(key, key), res.image))
            per_item_meta.append({"edit_key": key, **res.metadata})

        elapsed = time.perf_counter() - t0
        assert preprocessed is not None
        return PackResult(
            items=items,
            preprocessed_input=preprocessed,
            elapsed_seconds=elapsed,
            backend_name=self.backend_name,
            is_mock=is_mock,
            metadata={"count": len(items), "items": per_item_meta},
        )

    def unload(self) -> None:
        """释放底层模型资源（可选覆写）。"""


# ---------------------------------------------------------------------------
# 后端实现 1：Mock 演示后端（默认启用，零 GPU，优先匹配报告中的真实测试集样例）
# ---------------------------------------------------------------------------
class MockNaiWaBackend(NaiWaModelBackend):
    """未部署模型时的默认演示后端。

    工作策略：
    1. 始终执行真实的 ``to_square`` 预处理与参数校验；
    2. 若输入图像匹配仓库 ``report/comparisons/singles/`` 中的 4 个内置测试角色，
       且编辑类型属于 6 种预设表情之一，则直接返回对应的真实预计算 ``lora`` / ``base`` 结果图；
    3. 若为用户自定义上传图片或自由指令，则生成带完整调用参数水印的占位预览图，
       以便在未加载 16GB 基座模型前完整验证页面交互、差异热力图、打包导出与 API 接口。
    """

    backend_name = "mock"

    def __init__(self, singles_dir: Path | None = None):
        self.singles_dir = singles_dir or SINGLES_DIR
        self._sample_fingerprints: dict[str, np.ndarray] = {}
        self._load_sample_fingerprints()

    def _load_sample_fingerprints(self) -> None:
        if not self.singles_dir.is_dir():
            return
        for sample_id in SAMPLE_CHARACTERS:
            src_path = self.singles_dir / f"01-laugh__{sample_id}__src.jpg"
            if src_path.is_file():
                try:
                    with Image.open(src_path) as im:
                        thumb = im.convert("RGB").resize((64, 64), Image.BILINEAR)
                        self._sample_fingerprints[sample_id] = np.asarray(thumb, dtype=np.float32)
                except OSError:
                    continue

    def _match_builtin_sample(self, image: Image.Image) -> str | None:
        if not self._sample_fingerprints:
            return None
        thumb = np.asarray(image.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32)
        best_id: str | None = None
        best_mae = float("inf")
        for sample_id, fp in self._sample_fingerprints.items():
            mae = float(np.mean(np.abs(thumb - fp)))
            if mae < best_mae:
                best_mae = mae
                best_id = sample_id
        # JPEG 重编码或缩略图轻微差异下 MAE 通常 < 6.0
        return best_id if best_mae < 12.0 else None

    def health_check(self) -> BackendStatus:
        sample_count = len(self._sample_fingerprints)
        return BackendStatus(
            backend_name=self.backend_name,
            mode="mock",
            ready=True,
            is_mock=True,
            model_id=DEFAULT_BASE_MODEL,
            lora_id=DEFAULT_LORA_MODEL,
            device="cpu (mock)",
            details=(
                f"当前处于【接口预留 / Mock 演示模式】，尚未部署真实 GPU 模型。"
                f"已自动索引 {sample_count} 个内置测试集奶蛙样例；"
                "接入模型请设置 NAIWA_BACKEND=local 或 remote（详见 web/INTEGRATION_GUIDE.md）。"
            ),
        )

    def _render_placeholder(
        self,
        preprocessed: Image.Image,
        request: EditRequest,
        label: str,
        reason: str,
    ) -> Image.Image:
        out = preprocessed.copy()
        w, h = out.size
        # 略微柔化非核心边框并叠加清晰的半透明参数信息栏，便于确认接口已收到全部参数
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        # 顶部横幅
        top_h = max(56, h // 11)
        accent = (34, 139, 94, 215) if (request.use_lora and request.checkpoint != "base") else (71, 85, 105, 215)
        draw.rectangle([(0, 0), (w, top_h)], fill=accent)
        title_font = _load_cjk_font(max(18, w // 30))
        sub_font = _load_cjk_font(max(13, w // 46))

        mode_tag = "LoRA 模式" if (request.use_lora and request.checkpoint != "base") else "基座模型模式 (无 LoRA)"
        draw.text((16, max(8, top_h // 6)), f"[接口预留 · Mock 预览] {label} | {mode_tag}", fill=(255, 255, 255, 255), font=title_font)

        # 底部参数卡片
        bot_h = max(86, h // 7)
        draw.rectangle([(0, h - bot_h), (w, h)], fill=(15, 23, 42, 215))
        short_prompt = request.prompt if len(request.prompt) <= 44 else request.prompt[:43] + "…"
        lines = [
            f"指令: {short_prompt}",
            f"ckpt={request.checkpoint} | lora_scale={request.lora_scale:.2f} | steps={request.steps} | CFG={request.guidance_scale:.1f} | seed={request.seed}",
            f"说明: {reason}",
        ]
        y = h - bot_h + 10
        line_gap = max(22, bot_h // 3 - 4)
        for line in lines:
            draw.text((16, y), line, fill=(241, 245, 249, 255), font=sub_font)
            y += line_gap

        # 边框提示
        draw.rectangle([(2, 2), (w - 3, h - 3)], outline=accent, width=4)
        return Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")

    def edit_image(self, request: EditRequest) -> EditResult:
        validate_request(request)
        t0 = time.perf_counter()

        preprocessed = (
            to_square(request.image, size=request.resolution, padding_ratio=request.padding_ratio)
            if request.preprocess_square
            else ensure_rgb(request.image)
        )

        # 判断是否可命中 report/comparisons/singles/ 中的真实测试集预计算样例
        inferred_key = request.edit_key or _infer_edit_key_from_prompt(request.prompt)
        matched_sample = self._match_builtin_sample(request.image)
        use_lora = request.use_lora and request.checkpoint != "base" and request.lora_scale > 0

        if matched_sample and inferred_key in CANONICAL_PROMPTS:
            suffix = "lora" if use_lora else "base"
            candidate = self.singles_dir / f"{inferred_key}__{matched_sample}__{suffix}.jpg"
            if candidate.is_file():
                with Image.open(candidate) as im:
                    out = im.convert("RGB")
                if out.size != (request.resolution, request.resolution):
                    out = out.resize((request.resolution, request.resolution), Image.LANCZOS)
                elapsed = time.perf_counter() - t0
                return EditResult(
                    image=out,
                    preprocessed_input=preprocessed,
                    prompt_used=request.prompt,
                    seed=request.seed,
                    elapsed_seconds=elapsed,
                    backend_name=self.backend_name,
                    is_mock=True,
                    metadata={
                        "source": "precomputed_test_sample",
                        "matched_sample": matched_sample,
                        "edit_key": inferred_key,
                        "variant": suffix,
                        "checkpoint": request.checkpoint,
                        "lora_scale": request.lora_scale,
                        "steps": request.steps,
                        "guidance_scale": request.guidance_scale,
                        "resolution": request.resolution,
                        "note": "命中测试集内置样例，返回 report/comparisons/singles/ 中的真实预计算结果。",
                    },
                )

        label = EDIT_LABELS.get(inferred_key or "", "自定义编辑")
        reason = "自定义图片/指令处于 Mock 演示模式；接入真实模型接口后将执行 FLUX.2-klein + LoRA 推理。"
        out = self._render_placeholder(preprocessed, request, label=label, reason=reason)
        elapsed = time.perf_counter() - t0
        return EditResult(
            image=out,
            preprocessed_input=preprocessed,
            prompt_used=request.prompt,
            seed=request.seed,
            elapsed_seconds=elapsed,
            backend_name=self.backend_name,
            is_mock=True,
            metadata={
                "source": "mock_placeholder",
                "matched_sample": matched_sample,
                "edit_key": inferred_key,
                "checkpoint": request.checkpoint,
                "lora_scale": request.lora_scale,
                "steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "resolution": request.resolution,
                "note": reason,
            },
        )


# ---------------------------------------------------------------------------
# 后端实现 2：本地 GPU Diffusers 推理适配器（懒加载，部署时启用）
# ---------------------------------------------------------------------------
class LocalDiffusersBackend(NaiWaModelBackend):
    """单机 GPU 直连后端，完整对接 ``black-forest-labs/FLUX.2-klein-base-4B`` + ``ledeix/naiwa-flux2-klein-lora``。

    注意：本类延迟导入 ``torch`` 与 ``diffusers``，在无 GPU / 未安装 PyTorch 的本地前端环境中
    仍可安全导入；仅在调用 ``load()`` 或 ``edit_image()`` 时真正加载权重。
    """

    backend_name = "local_diffusers"

    def __init__(
        self,
        base_model: str | None = None,
        lora_model: str | None = None,
        merged_model: str | None = None,
        low_vram: bool | None = None,
        device: str | None = None,
    ):
        self.base_model = base_model or os.getenv("NAIWA_BASE_MODEL", DEFAULT_BASE_MODEL)
        self.lora_model = lora_model or os.getenv("NAIWA_LORA_MODEL", DEFAULT_LORA_MODEL)
        self.merged_model = merged_model or os.getenv("NAIWA_MERGED_MODEL") or None
        if low_vram is None:
            low_vram = os.getenv("NAIWA_LOW_VRAM", "0").strip().lower() in ("1", "true", "yes")
        self.low_vram = low_vram
        self.device = device or os.getenv("NAIWA_DEVICE", "cuda")

        self._lock = threading.Lock()
        self._pipe: Any = None
        self._loaded_checkpoint: str | None = None
        self._loaded_merged: bool = False

    def health_check(self) -> BackendStatus:
        try:
            import torch  # type: ignore

            cuda_ok = torch.cuda.is_available()
            dev_info = torch.cuda.get_device_name(0) if cuda_ok else "cpu (CUDA unavailable)"
        except ImportError:
            return BackendStatus(
                backend_name=self.backend_name,
                mode="local",
                ready=False,
                is_mock=False,
                model_id=self.base_model,
                lora_id=self.lora_model,
                device="unavailable",
                details="当前环境未安装 torch / diffusers，请先按 lora/requirements.txt 安装 GPU 推理依赖。",
            )

        loaded_text = f"已加载 ({self._loaded_checkpoint})" if self._pipe is not None else "待首次请求时懒加载"
        return BackendStatus(
            backend_name=self.backend_name,
            mode="local",
            ready=True,
            is_mock=False,
            model_id=self.merged_model or self.base_model,
            lora_id=self.lora_model,
            device=dev_info,
            details=f"本地 Diffusers 后端就绪，{loaded_text}，low_vram={self.low_vram}。",
        )

    def _ensure_pipeline(self, checkpoint: str, lora_scale: float, use_lora: bool) -> Any:
        import torch  # type: ignore
        from diffusers import Flux2KleinPipeline  # type: ignore

        want_merged = checkpoint == "merged"
        if want_merged and not self.merged_model:
            raise RuntimeError("选择了 merged 权重，但未配置环境变量 NAIWA_MERGED_MODEL。")

        # 切换普通基座 <-> 合并模型时重建 pipeline
        if self._pipe is None or self._loaded_merged != want_merged:
            self.unload()
            model_path = self.merged_model if want_merged else self.base_model
            pipe = Flux2KleinPipeline.from_pretrained(model_path, torch_dtype=torch.bfloat16)
            if self.low_vram:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(self.device)
            self._pipe = pipe
            self._loaded_merged = want_merged
            self._loaded_checkpoint = "merged" if want_merged else None

        if want_merged:
            return self._pipe

        # 动态加载 / 切换 LoRA checkpoint
        if use_lora and checkpoint != "base" and lora_scale > 0:
            if self._loaded_checkpoint != checkpoint:
                if self._loaded_checkpoint in ("checkpoint-2000", "checkpoint-1500"):
                    self._pipe.unload_lora_weights()
                kwargs: dict[str, Any] = {"adapter_name": "naiwa"}
                if checkpoint == "checkpoint-1500":
                    kwargs["subfolder"] = "checkpoint-1500"
                self._pipe.load_lora_weights(self.lora_model, **kwargs)
                self._loaded_checkpoint = checkpoint
            self._pipe.enable_lora()
            self._pipe.set_adapters(["naiwa"], adapter_weights=[float(lora_scale)])
        else:
            if self._loaded_checkpoint in ("checkpoint-2000", "checkpoint-1500"):
                self._pipe.disable_lora()

        return self._pipe

    def edit_image(self, request: EditRequest) -> EditResult:
        validate_request(request)
        import torch  # type: ignore

        preprocessed = (
            to_square(request.image, size=request.resolution, padding_ratio=request.padding_ratio)
            if request.preprocess_square
            else ensure_rgb(request.image)
        )

        t0 = time.perf_counter()
        with self._lock:
            pipe = self._ensure_pipeline(
                checkpoint=request.checkpoint,
                lora_scale=request.lora_scale,
                use_lora=request.use_lora,
            )
            generator = torch.Generator("cpu").manual_seed(request.seed)
            with torch.inference_mode():
                out = pipe(
                    image=preprocessed,
                    prompt=request.prompt,
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    generator=generator,
                ).images[0]

        elapsed = time.perf_counter() - t0
        return EditResult(
            image=out.convert("RGB"),
            preprocessed_input=preprocessed,
            prompt_used=request.prompt,
            seed=request.seed,
            elapsed_seconds=elapsed,
            backend_name=self.backend_name,
            is_mock=False,
            metadata={
                "checkpoint": request.checkpoint,
                "lora_scale": request.lora_scale,
                "steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "resolution": request.resolution,
                "use_lora": request.use_lora,
                "low_vram": self.low_vram,
            },
        )

    def unload(self) -> None:
        if self._pipe is not None:
            self._pipe = None
            self._loaded_checkpoint = None
            self._loaded_merged = False
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 后端实现 3：远程 HTTP API 适配器（前后端分离部署）
# ---------------------------------------------------------------------------
class RemoteHTTPBackend(NaiWaModelBackend):
    """通过 HTTP/JSON 调用独立 GPU 推理服务（配套 ``inference_server_template.py``）。"""

    backend_name = "remote_http"

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ):
        self.api_url = (api_url or os.getenv("NAIWA_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("NAIWA_API_KEY", "")
        self.timeout = float(timeout if timeout is not None else os.getenv("NAIWA_API_TIMEOUT", "180"))

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health_check(self) -> BackendStatus:
        import httpx

        try:
            resp = httpx.get(f"{self.api_url}/health", headers=self._headers(), timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
            return BackendStatus(
                backend_name=self.backend_name,
                mode="remote",
                ready=bool(data.get("ready", True)),
                is_mock=bool(data.get("is_mock", False)),
                model_id=str(data.get("model_id", DEFAULT_BASE_MODEL)),
                lora_id=str(data.get("lora_id", DEFAULT_LORA_MODEL)),
                device=str(data.get("device", "remote")),
                details=f"已连接远程推理服务 {self.api_url}：{data.get('details', 'OK')}",
            )
        except Exception as exc:
            return BackendStatus(
                backend_name=self.backend_name,
                mode="remote",
                ready=False,
                is_mock=False,
                model_id=DEFAULT_BASE_MODEL,
                lora_id=DEFAULT_LORA_MODEL,
                device="unreachable",
                details=f"无法连接远程推理服务 {self.api_url}：{exc}",
            )

    def edit_image(self, request: EditRequest) -> EditResult:
        validate_request(request)
        import httpx

        preprocessed = (
            to_square(request.image, size=request.resolution, padding_ratio=request.padding_ratio)
            if request.preprocess_square
            else ensure_rgb(request.image)
        )
        payload = {
            "image_base64": encode_image_base64(preprocessed),
            "prompt": request.prompt,
            "edit_key": request.edit_key,
            "seed": request.seed,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "lora_scale": request.lora_scale,
            "resolution": request.resolution,
            "checkpoint": request.checkpoint,
            "use_lora": request.use_lora,
            "preprocess_square": False,  # 前端已预处理完毕，避免重复缩放
            "extra": request.extra,
        }
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.api_url}/v1/edit",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        out_img = decode_image_base64(body["image_base64"])
        elapsed = float(body.get("elapsed_seconds", time.perf_counter() - t0))
        return EditResult(
            image=out_img,
            preprocessed_input=preprocessed,
            prompt_used=str(body.get("prompt_used", request.prompt)),
            seed=int(body.get("seed", request.seed)),
            elapsed_seconds=elapsed,
            backend_name=self.backend_name,
            is_mock=bool(body.get("is_mock", False)),
            metadata=dict(body.get("metadata", {})),
        )

    def compare_base_vs_lora(self, request: EditRequest) -> CompareResult:
        validate_request(request)
        import httpx

        preprocessed = (
            to_square(request.image, size=request.resolution, padding_ratio=request.padding_ratio)
            if request.preprocess_square
            else ensure_rgb(request.image)
        )
        payload = {
            "image_base64": encode_image_base64(preprocessed),
            "prompt": request.prompt,
            "edit_key": request.edit_key,
            "seed": request.seed,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "lora_scale": request.lora_scale,
            "resolution": request.resolution,
            "checkpoint": request.checkpoint,
            "preprocess_square": False,
            "extra": request.extra,
        }
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.api_url}/v1/compare",
            json=payload,
            headers=self._headers(),
            timeout=self.timeout * 2,
        )
        if resp.status_code == 404:
            return super().compare_base_vs_lora(request)
        resp.raise_for_status()
        body = resp.json()
        return CompareResult(
            preprocessed_input=preprocessed,
            base_image=decode_image_base64(body["base_image_base64"]),
            lora_image=decode_image_base64(body["lora_image_base64"]),
            prompt_used=str(body.get("prompt_used", request.prompt)),
            seed=int(body.get("seed", request.seed)),
            elapsed_seconds=float(body.get("elapsed_seconds", time.perf_counter() - t0)),
            backend_name=self.backend_name,
            is_mock=bool(body.get("is_mock", False)),
            metadata=dict(body.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# 后端注册表与全局单例管理
# ---------------------------------------------------------------------------
BackendFactory = Callable[..., NaiWaModelBackend]

_BACKEND_REGISTRY: dict[str, BackendFactory] = {
    "mock": MockNaiWaBackend,
    "local": LocalDiffusersBackend,
    "remote": RemoteHTTPBackend,
}

_ACTIVE_BACKEND_LOCK = threading.Lock()
_ACTIVE_BACKEND: NaiWaModelBackend | None = None


def register_backend(name: str, factory: BackendFactory) -> None:
    """注册自定义模型推理后端工厂，供 ``create_backend(name)`` 或 ``--backend <name>`` 使用。"""
    key = name.strip().lower()
    if not key:
        raise ValueError("后端名称不能为空。")
    _BACKEND_REGISTRY[key] = factory


def list_backends() -> list[str]:
    return sorted(_BACKEND_REGISTRY.keys())


def create_backend(mode: str | None = None, **kwargs: Any) -> NaiWaModelBackend:
    selected = (mode or os.getenv("NAIWA_BACKEND", "mock")).strip().lower()
    if selected not in _BACKEND_REGISTRY:
        raise ValueError(f"未知后端模式 '{selected}'，可选：{list_backends()}")
    return _BACKEND_REGISTRY[selected](**kwargs)


def get_active_backend() -> NaiWaModelBackend:
    global _ACTIVE_BACKEND
    with _ACTIVE_BACKEND_LOCK:
        if _ACTIVE_BACKEND is None:
            _ACTIVE_BACKEND = create_backend()
        return _ACTIVE_BACKEND


def set_active_backend(backend: NaiWaModelBackend) -> None:
    """显式注入后端实例（适用于单元测试或自定义模型集成）。"""
    global _ACTIVE_BACKEND
    with _ACTIVE_BACKEND_LOCK:
        _ACTIVE_BACKEND = backend


def reset_active_backend() -> None:
    global _ACTIVE_BACKEND
    with _ACTIVE_BACKEND_LOCK:
        if _ACTIVE_BACKEND is not None:
            _ACTIVE_BACKEND.unload()
        _ACTIVE_BACKEND = None
