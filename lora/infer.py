"""用训练好的 LoRA 对奶蛙图片做指令编辑。

单张:
    python infer.py --lora ../outputs/naiwa-lora-r32/final --image 某张奶蛙.png --prompt "让它哭" --out out.png
    python infer.py --lora ... --image x.png --edit 06-surprised          # 使用数据集的标准指令
测试集批量（输出 原图|目标|LoRA[|基座] 对比图）:
    python infer.py --lora ... --split test --data_root ../data/LoRA最终数据集 --out_dir ../outputs/test_vis --compare_base
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

from naiwa_data import CANONICAL_PROMPTS, load_split


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    p.add_argument("--lora", default=None, help="LoRA 目录（含 pytorch_lora_weights.safetensors）；不给则用原始模型")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--image")
    p.add_argument("--prompt")
    p.add_argument("--edit", choices=sorted(CANONICAL_PROMPTS), help="使用数据集中该编辑类型的标准指令")
    p.add_argument("--out", default="out.png")
    p.add_argument("--split", choices=["val", "test"], help="在验证/测试集上批量推理")
    p.add_argument("--data_root")
    p.add_argument("--out_dir", default="test_vis")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--compare_base", action="store_true", help="批量模式下同时输出不加 LoRA 的结果")
    p.add_argument("--resolution", type=int, default=1024, help="参考图会缩放到该边长（正方形）")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu_offload", action="store_true", help="显存不足时启用（约 13GB 以下）")
    return p.parse_args()


def load_pipe(args):
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    if args.lora:
        pipe.load_lora_weights(args.lora, adapter_name="naiwa")
        pipe.set_adapters(["naiwa"], adapter_weights=[args.lora_scale])
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def edit(pipe, args, image: Image.Image, prompt: str, seed: int) -> Image.Image:
    r = args.resolution
    image = image.convert("RGB")
    if image.size != (r, r):
        # 居中放到白底正方形上，保持与训练数据（白底、正方形）一致
        s = r / max(image.size)
        im = image.resize((round(image.width * s), round(image.height * s)), Image.LANCZOS)
        canvas = Image.new("RGB", (r, r), "white")
        canvas.paste(im, ((r - im.width) // 2, (r - im.height) // 2))
        image = canvas
    g = torch.Generator("cpu").manual_seed(seed)
    return pipe(
        image=image,
        prompt=prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=g,
    ).images[0]


def main():
    args = parse_args()
    pipe = load_pipe(args)

    if args.split:
        pairs = load_split(args.data_root, args.split)[: args.limit]
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        root = Path(args.data_root)
        for i, pr in enumerate(pairs):
            src = Image.open(root / pr.source).convert("RGB")
            tgt = Image.open(root / pr.target).convert("RGB")
            cols = [src, tgt]
            if args.lora:
                pipe.enable_lora()
            cols.append(edit(pipe, args, src, pr.prompt, args.seed + i))
            if args.compare_base and args.lora:
                pipe.disable_lora()
                cols.append(edit(pipe, args, src, pr.prompt, args.seed + i))
            t = 384
            row = Image.new("RGB", (t * len(cols), t), "white")
            for c, im in enumerate(cols):
                row.paste(im.resize((t, t), Image.LANCZOS), (c * t, 0))
            name = Path(pr.target).parent.name + "_" + pr.edit_key
            row.save(out_dir / f"{name}.jpg", quality=92)
            cols[2].save(out_dir / f"{name}_lora.png")
            print(f"[{i + 1}/{len(pairs)}] {name}")
        return

    if not args.image:
        raise SystemExit("请提供 --image，或使用 --split 批量模式")
    prompt = args.prompt or (CANONICAL_PROMPTS[args.edit] if args.edit else None)
    if not prompt:
        raise SystemExit("请提供 --prompt 或 --edit")
    out = edit(pipe, args, Image.open(args.image), prompt, args.seed)
    out.save(args.out)
    print("已保存", args.out)


if __name__ == "__main__":
    main()
