"""奶蛙编辑数据集：元数据读取、编辑类型和指令增广。

数据目录（解压 naiwa-lora-final.zip 后）:
    LoRA最终数据集/
        originals/<id>.png              原图（参考图）
        edits/<id>/<NN-key>-seed<S>.png 编辑后图像（目标图）
        metadata.json / metadata_val.json / metadata_test.json
            每条: {"edit_image": 原图相对路径, "image": 目标图相对路径, "prompt": 指令}
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

SPLIT_FILES = {
    "train": "metadata.json",
    "val": "metadata_val.json",
    "test": "metadata_test.json",
}

# 数据集中使用的 6 条原始指令（canonical prompt），与 metadata 中完全一致。
CANONICAL_PROMPTS = {
    "01-laugh": "让图中的奶蛙双手捂住肚子，上半身微微前倾，嘴巴大张，嘴角高高扬起。原图中露出的眼睛完全笑闭，弯成向上的弧线，表现出笑得停不下来的样子。眼角和脸颊保持干爽。",
    "02-happy-tears": "让图中的奶蛙笑出眼泪。嘴巴张开，嘴角明显上扬，脸颊抬起，露出的眼睛笑得眯成细缝。从可见的眼角流出几滴泪珠，沿着鼓起的脸颊滑落。泪珠只出现在露出的眼角和脸颊皮肤上。",
    "03-sad-tears": "让图中的奶蛙略微低头，视线下垂，嘴角明显向下弯，嘴巴微张，神情委屈低落。露出的眼眶含泪，泪水从可见的眼角沿脸颊向下流。",
    "04-thinking": "让图中的奶蛙用一只手轻轻扶住侧额，头略微向扶头的一侧倾斜，视线看向斜下方，嘴巴自然闭合。神情专注，像是在认真琢磨一件事。眼角和脸颊保持干爽。",
    "05-speechless": "让图中的奶蛙上眼睑半垂，眼珠微微偏向一侧，嘴巴闭合并抿成一条平直的线。整体表情平静，带一点拿对方没办法的感觉。眼角和脸颊保持干爽。",
    "06-surprised": "让图中的奶蛙双手抬起贴在头部两侧，手肘向外。露出的眼睛睁圆，目光看向前方，嘴巴张成明显的圆形，表现出难以置信的惊讶。眼角和脸颊保持干爽。",
}

EDIT_LABELS = {
    "01-laugh": "捧腹大笑",
    "02-happy-tears": "笑到流泪",
    "03-sad-tears": "伤心哭泣",
    "04-thinking": "扶头沉思",
    "05-speechless": "无语",
    "06-surprised": "抱头惊讶",
}

# 指令增广：数据只有 6 条固定长指令，模型容易只认这 6 句话。
# 训练时按概率替换为同义的短/中/长指令，使 LoRA 能响应用户更自然的说法。
# 每条改写都必须与目标图的内容一致（例如“捧腹大笑”的目标图是双手捂肚子、没有眼泪）。
PROMPT_VARIANTS = {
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

_EDIT_KEY_RE = re.compile(r"(0\d-[a-z-]+?)-seed\d+\.png$")


def edit_key_from_path(path: str) -> str:
    m = _EDIT_KEY_RE.search(path)
    if not m or m.group(1) not in CANONICAL_PROMPTS:
        raise ValueError(f"无法从文件名识别编辑类型: {path}")
    return m.group(1)


@dataclass
class Pair:
    source: str  # 原图相对路径（参考图）
    target: str  # 编辑后图像相对路径
    prompt: str  # metadata 中的原始指令
    edit_key: str


def load_split(data_root: str | Path, split: str) -> list[Pair]:
    data_root = Path(data_root)
    records = json.loads((data_root / SPLIT_FILES[split]).read_text(encoding="utf-8"))
    pairs = []
    for r in records:
        key = edit_key_from_path(r["image"])
        if r["prompt"] != CANONICAL_PROMPTS[key]:
            raise ValueError(f"{r['image']} 的指令与类型 {key} 的标准指令不一致，请检查 metadata")
        pairs.append(Pair(source=r["edit_image"], target=r["image"], prompt=r["prompt"], edit_key=key))
    return pairs


def all_prompts(use_variants: bool = True) -> list[str]:
    """预计算文本 embedding 时需要覆盖的全部指令，第 0 条固定为空串（CFG 的负向条件）。"""
    prompts = [""] + list(CANONICAL_PROMPTS.values())
    if use_variants:
        for key in CANONICAL_PROMPTS:
            prompts += PROMPT_VARIANTS[key]
    seen, out = set(), []
    for p in prompts:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def pick_prompt(pair: Pair, variant_prob: float, rng=random) -> str:
    if variant_prob > 0 and rng.random() < variant_prob:
        return rng.choice(PROMPT_VARIANTS[pair.edit_key])
    return pair.prompt
