"""预计算文本 embedding 与 VAE latent，训练时只需加载 transformer。

用法:
    python precompute.py --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res1024 --resolution 1024

输出:
    cache_dir/text_embeds.safetensors   每条指令一个 (512, 7680) bf16 张量，键为序号字符串
    cache_dir/prompts.json              指令文本列表，下标对应上面的键（第 0 条为空串）
    cache_dir/latents/<图像相对路径>.safetensors  {"latent": (128,h,w), "latent_flip": 水平翻转版本}
    cache_dir/meta.json                 分辨率、模型等信息，训练脚本会校验
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
from diffusers.pipelines.flux2.image_processor import Flux2ImageProcessor
from PIL import Image, ImageOps
from safetensors.torch import save_file
from tqdm import tqdm

from flux2_utils import encode_images
from naiwa_data import SPLIT_FILES, all_prompts, load_split

MAX_SEQ_LEN = 512  # 与 pipeline 默认 max_sequence_length 一致（文本始终 pad 到 512）


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    p.add_argument("--data_root", required=True, help="解压后的 LoRA最终数据集 目录")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--resolution", type=int, default=1024, help="正方形边长，须为 16 的倍数")
    p.add_argument("--no_flip", action="store_true", help="不预计算水平翻转版本")
    p.add_argument("--no_prompt_variants", action="store_true", help="只编码数据集中的原始指令")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--skip_text", action="store_true")
    p.add_argument("--skip_latents", action="store_true")
    return p.parse_args()


@torch.no_grad()
def encode_text(args, cache: Path, device):
    pipe = Flux2KleinPipeline.from_pretrained(args.model, transformer=None, vae=None, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(device).eval()
    prompts = all_prompts(use_variants=not args.no_prompt_variants)
    embeds = {}
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="text"):
        chunk = prompts[i : i + args.batch_size]
        pe, _ = pipe.encode_prompt(chunk, device=device, max_sequence_length=MAX_SEQ_LEN)
        for j, e in enumerate(pe):
            embeds[str(i + j)] = e.to(torch.bfloat16).cpu().contiguous()
    save_file(embeds, str(cache / "text_embeds.safetensors"))
    (cache / "prompts.json").write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"编码了 {len(prompts)} 条指令，embedding 形状 {tuple(next(iter(embeds.values())).shape)}")
    del pipe
    torch.cuda.empty_cache()


@torch.no_grad()
def encode_latents(args, cache: Path, device):
    root = Path(args.data_root)
    files = set()
    for split in SPLIT_FILES:
        for pr in load_split(root, split):
            files.update([pr.source, pr.target])
    files = sorted(files)

    vae = AutoencoderKLFlux2.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    # 与 Flux2KleinPipeline 处理参考图的方式一致（resize + center crop，归一化到 [-1,1]）
    proc = Flux2ImageProcessor(vae_scale_factor=2 ** (len(vae.config.block_out_channels) - 1) * 2)
    res = args.resolution
    warned = False
    todo = [f for f in files if not (cache / "latents" / f"{f}.safetensors").exists()]
    print(f"共 {len(files)} 张图，待编码 {len(todo)} 张")
    for i in tqdm(range(0, len(todo), args.batch_size), desc="vae"):
        chunk = todo[i : i + args.batch_size]
        imgs = []
        for f in chunk:
            im = Image.open(root / f).convert("RGB")
            if im.width != im.height and not warned:
                print(f"警告: {f} 不是正方形，将中心裁剪")
                warned = True
            imgs.append(im)
        pix = torch.cat([proc.preprocess(im, height=res, width=res, resize_mode="crop") for im in imgs])
        lat = encode_images(vae, pix).cpu()
        if not args.no_flip:
            pix_f = torch.cat(
                [proc.preprocess(ImageOps.mirror(im), height=res, width=res, resize_mode="crop") for im in imgs]
            )
            lat_f = encode_images(vae, pix_f).cpu()
        for j, f in enumerate(chunk):
            out = cache / "latents" / f"{f}.safetensors"
            out.parent.mkdir(parents=True, exist_ok=True)
            d = {"latent": lat[j].contiguous()}
            if not args.no_flip:
                d["latent_flip"] = lat_f[j].contiguous()
            save_file(d, str(out))


def main():
    args = parse_args()
    assert args.resolution % 16 == 0, "resolution 必须是 16 的倍数"
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "meta.json"
    meta = {"model": args.model, "resolution": args.resolution, "flip": not args.no_flip, "max_seq_len": MAX_SEQ_LEN}
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if {k: old.get(k) for k in meta} != meta:
            raise SystemExit(f"cache_dir 中已有不同设置的缓存: {old}，请换一个 cache_dir")
    meta_path.write_text(json.dumps(meta, indent=1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.skip_text:
        encode_text(args, cache, device)
    if not args.skip_latents:
        encode_latents(args, cache, device)
    print("完成:", cache)


if __name__ == "__main__":
    main()
