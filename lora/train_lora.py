"""FLUX.2-klein-base-4B 指令编辑 LoRA 训练脚本（奶蛙表情编辑）。

训练目标（rectified flow / flow matching）:
    x0  = 目标图（编辑后）latent，  c = 参考图（原图）latent，  ε ~ N(0, I)
    x_σ = (1-σ)·x0 + σ·ε
    transformer([x_σ tokens ; c tokens], 指令 embedding, σ) 预测速度 v = ε - x0
    loss = ||v_pred - (ε - x0)||²   （只在目标图 token 上计算）
与 Flux2KleinPipeline 推理时的输入完全一致：参考图 token 拼接在序列末尾、位置 id 的 t=10。

先运行 precompute.py 生成缓存，再:
    accelerate launch train_lora.py --data_root ../data/LoRA最终数据集 --cache_dir ../cache/res1024 \
        --output_dir ../outputs/naiwa-lora-r32
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from flux2_utils import make_ids, sample_sigmas, transformer_forward
from naiwa_data import PROMPT_VARIANTS, Pair, load_split, pick_prompt


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # 路径
    p.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-4B")
    p.add_argument("--data_root", required=True)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--resume", action="store_true", help="从 output_dir 中最新的 checkpoint 继续")
    # LoRA
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=float, default=None, help="默认等于 rank")
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument(
        "--lora_targets",
        default="all",
        choices=["attn", "all"],
        help="attn: 只训练注意力投影（同 diffusers 官方脚本）；all: 再加上双流块的文本投影与 FFN",
    )
    # 优化
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_scheduler", default="constant_with_warmup")
    p.add_argument("--lr_warmup_steps", type=int, default=100)
    p.add_argument("--max_train_steps", type=int, default=3000)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--adam_weight_decay", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--use_8bit_adam", action="store_true")
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "bf16"])
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    # 数据增广与时间步
    p.add_argument("--prompt_variant_prob", type=float, default=0.5, help="把指令换成同义改写的概率，0 表示只用原始指令")
    p.add_argument("--flip_prob", type=float, default=0.5, help="参考图与目标图同时水平翻转的概率")
    p.add_argument("--timestep_sampling", default="shift", choices=["shift", "uniform", "logit_normal"])
    p.add_argument("--logit_mean", type=float, default=0.0)
    p.add_argument("--logit_std", type=float, default=1.0)
    # 验证与保存
    p.add_argument("--checkpointing_steps", type=int, default=500)
    p.add_argument("--checkpoints_total_limit", type=int, default=None)
    p.add_argument("--val_loss_steps", type=int, default=250, help="每隔多少步计算一次验证集 loss，0 关闭")
    p.add_argument("--val_loss_max_samples", type=int, default=60)
    p.add_argument("--validation_steps", type=int, default=500, help="每隔多少步生成验证图，0 关闭")
    p.add_argument("--num_validation_images", type=int, default=6, help="从验证集中每种编辑各取若干张")
    p.add_argument("--validation_inference_steps", type=int, default=28)
    p.add_argument("--validation_guidance_scale", type=float, default=4.0)
    p.add_argument("--validate_at_start", action="store_true", help="训练前先用原始模型生成一次验证图作对照")
    p.add_argument("--report_to", default="tensorboard")
    p.add_argument("--dataloader_num_workers", type=int, default=2)
    args = p.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = float(args.rank)
    return args


# ----------------------------------------------------------------------------- 数据


class TextEmbedTable:
    """预计算的指令 embedding（全部常驻 CPU 内存，约 8MB/条）。"""

    def __init__(self, cache: Path):
        self.prompts: list[str] = json.loads((cache / "prompts.json").read_text(encoding="utf-8"))
        tensors = load_file(str(cache / "text_embeds.safetensors"))
        self.embeds = torch.stack([tensors[str(i)] for i in range(len(self.prompts))])  # (N,512,7680)
        self.index = {p: i for i, p in enumerate(self.prompts)}

    def idx(self, prompt: str) -> int:
        if prompt not in self.index:
            raise KeyError(f"指令未预计算，请重新运行 precompute.py: {prompt}")
        return self.index[prompt]

    def get(self, idxs) -> torch.Tensor:
        return self.embeds[torch.as_tensor(idxs)]


class CachedPairDataset(Dataset):
    def __init__(self, pairs: list[Pair], cache: Path, table: TextEmbedTable, variant_prob=0.0, flip_prob=0.0):
        self.pairs, self.cache, self.table = pairs, cache, table
        self.variant_prob, self.flip_prob = variant_prob, flip_prob
        for pr in pairs:  # 尽早发现缺失的缓存
            for f in (pr.source, pr.target):
                if not (cache / "latents" / f"{f}.safetensors").exists():
                    raise FileNotFoundError(f"缺少 latent 缓存: {f}，请先运行 precompute.py")

    def __len__(self):
        return len(self.pairs)

    def _load(self, rel: str, flip: bool) -> torch.Tensor:
        d = load_file(str(self.cache / "latents" / f"{rel}.safetensors"))
        return d["latent_flip"] if flip else d["latent"]

    def __getitem__(self, i):
        pr = self.pairs[i]
        # 用全局 random：DataLoader 会为每个 worker 设置不同的种子
        flip = self.flip_prob > 0 and random.random() < self.flip_prob
        prompt = pick_prompt(pr, self.variant_prob, random)
        return {
            "target": self._load(pr.target, flip),
            "source": self._load(pr.source, flip),
            "prompt_idx": self.table.idx(prompt),
        }


def collate(batch):
    return {
        "target": torch.stack([b["target"] for b in batch]),
        "source": torch.stack([b["source"] for b in batch]),
        "prompt_idx": [b["prompt_idx"] for b in batch],
    }


# ----------------------------------------------------------------------------- LoRA


def lora_target_modules(transformer, which: str) -> list[str]:
    """按模块全名列出要挂 LoRA 的 nn.Linear（避免后缀匹配到 ModuleList 等非线性层）。"""
    attn = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.to_qkv_mlp_proj")
    single_out = "attn.to_out"  # 单流块的输出投影是 nn.Linear，双流块的是 ModuleList
    extra = (
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
        "ff.linear_in",
        "ff.linear_out",
        "ff_context.linear_in",
        "ff_context.linear_out",
    )
    suffixes = attn + (extra if which == "all" else ())
    names = []
    for name, m in transformer.named_modules():
        if not isinstance(m, torch.nn.Linear):
            continue
        if name.endswith(suffixes) or (name.startswith("single_transformer_blocks.") and name.endswith(single_out)):
            names.append(name)
    return names


def save_lora(transformer, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    state = get_peft_model_state_dict(transformer)
    # diffusers 格式，可直接 pipe.load_lora_weights(out_dir)
    Flux2KleinPipeline.save_lora_weights(
        out_dir,
        transformer_lora_layers=state,
        transformer_lora_adapter_metadata=transformer.peft_config["default"].to_dict(),
    )
    # 原始 peft 格式，用于断点续训
    save_file({k: v.detach().cpu().contiguous() for k, v in state.items()}, str(out_dir / "adapter_peft.safetensors"))


# ----------------------------------------------------------------------------- 验证


@torch.no_grad()
def compute_val_loss(transformer, loader, table, ids, device, dtype, accelerator, sigmas_eval=(0.3, 0.6, 0.85, 0.95)):
    """在固定噪声与固定 σ 上评估，曲线可直接比较不同步数/不同设置。"""
    transformer.eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    tot, n = 0.0, 0
    for batch in loader:
        x0 = batch["target"].to(device, dtype)
        c = batch["source"].to(device, dtype)
        b = x0.shape[0]
        pe = table.get(batch["prompt_idx"]).to(device, dtype)
        tgt_ids, ref_ids, txt_ids = (t[:b] for t in ids)
        for s in sigmas_eval:
            noise = torch.randn(x0.shape, generator=gen).to(device, dtype)
            sig = torch.full((b,), s, device=device)
            xt = (1 - s) * x0 + s * noise
            with accelerator.autocast():
                v = transformer_forward(transformer, xt, c, sig, pe, tgt_ids, ref_ids, txt_ids)
            tot += F.mse_loss(v.float(), (noise - x0).float(), reduction="sum").item() / v[0].numel()
            n += b
    transformer.train()
    return tot / max(n, 1)


def pick_validation_pairs(val_pairs: list[Pair], n: int) -> list[Pair]:
    by_key: dict[str, list[Pair]] = {}
    for pr in val_pairs:
        by_key.setdefault(pr.edit_key, []).append(pr)
    keys = sorted(by_key)
    out, i = [], 0
    while len(out) < n and any(by_key.values()):
        k = keys[i % len(keys)]
        if by_key[k]:
            # 每种编辑轮流取，且尽量来自不同原图
            out.append(by_key[k].pop((len(out) * 7) % len(by_key[k])))
        i += 1
    return out


@torch.no_grad()
def run_validation(args, transformer, vae, scheduler, table, val_pairs, step, accelerator, dtype):
    transformer.eval()
    pipe = Flux2KleinPipeline(
        scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None, transformer=transformer
    )
    pipe.set_progress_bar_config(disable=True)
    res = json.loads((Path(args.cache_dir) / "meta.json").read_text())["resolution"]
    neg = table.get([table.idx("")]).to(accelerator.device, dtype)
    tiles = []
    for k, pr in enumerate(val_pairs):
        src = Image.open(Path(args.data_root) / pr.source).convert("RGB").resize((res, res), Image.LANCZOS)
        tgt = Image.open(Path(args.data_root) / pr.target).convert("RGB").resize((res, res), Image.LANCZOS)
        pe = table.get([table.idx(pr.prompt)]).to(accelerator.device, dtype)
        g = torch.Generator(device=accelerator.device).manual_seed(args.seed + k)
        with accelerator.autocast():
            out = pipe(
                image=src,
                prompt_embeds=pe,
                negative_prompt_embeds=neg,
                num_inference_steps=args.validation_inference_steps,
                guidance_scale=args.validation_guidance_scale,
                generator=g,
            ).images[0]
        tiles.append((src, tgt, out))
    # 每行: 原图 | 数据集目标 | 模型输出
    t = 384
    grid = Image.new("RGB", (t * 3, t * len(tiles)), "white")
    for r, row in enumerate(tiles):
        for c, im in enumerate(row):
            grid.paste(im.resize((t, t), Image.LANCZOS), (c * t, r * t))
    out_dir = Path(args.output_dir) / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.save(out_dir / f"step_{step:06d}.jpg", quality=90)
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            import numpy as np

            tracker.writer.add_image("validation", np.asarray(grid), step, dataformats="HWC")
    del pipe
    transformer.train()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- 主流程


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    cache = Path(args.cache_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_dir=str(out_dir / "logs"),
    )
    set_seed(args.seed, device_specific=True)  # 多卡时每张卡的噪声与增广不同
    device = accelerator.device
    dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float32

    meta = json.loads((cache / "meta.json").read_text())
    if meta["model"] != args.model:
        raise SystemExit(f"缓存使用的模型 {meta['model']} 与 --model {args.model} 不一致")
    if args.flip_prob > 0 and not meta["flip"]:
        raise SystemExit("缓存中没有翻转版本，请设置 --flip_prob 0 或重新预计算")
    res = meta["resolution"]
    lat_hw = res // 16

    # ---------------- 数据
    table = TextEmbedTable(cache)
    train_pairs = load_split(args.data_root, "train")
    val_pairs = load_split(args.data_root, "val")
    if args.prompt_variant_prob > 0:
        missing = [v for vs in PROMPT_VARIANTS.values() for v in vs if v not in table.index]
        if missing:
            raise SystemExit(f"有 {len(missing)} 条改写指令未预计算（可能用了 --no_prompt_variants），请重新预计算或设 --prompt_variant_prob 0")
    train_ds = CachedPairDataset(train_pairs, cache, table, args.prompt_variant_prob, args.flip_prob)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=args.dataloader_num_workers,
        drop_last=True,
        persistent_workers=args.dataloader_num_workers > 0,
    )
    rng = random.Random(0)
    val_subset = rng.sample(val_pairs, min(args.val_loss_max_samples, len(val_pairs)))
    val_loader = DataLoader(CachedPairDataset(val_subset, cache, table), batch_size=1, collate_fn=collate)

    # ---------------- 模型
    transformer = Flux2Transformer2DModel.from_pretrained(args.model, subfolder="transformer", torch_dtype=dtype)
    transformer.requires_grad_(False)
    targets = lora_target_modules(transformer, args.lora_targets)
    transformer.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=targets,
        )
    )
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.to(device)
    cast_training_params(transformer, dtype=torch.float32)  # LoRA 参数用 fp32 训练，基座保持 bf16
    params = [p for p in transformer.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    accelerator.print(f"LoRA 目标层 {len(targets)} 个，可训练参数 {n_params / 1e6:.2f}M，分辨率 {res}")

    vae = scheduler = val_vis_pairs = None
    if args.validation_steps > 0 and accelerator.is_main_process:
        vae = AutoencoderKLFlux2.from_pretrained(args.model, subfolder="vae", torch_dtype=dtype).to(device)
        vae.requires_grad_(False)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.model, subfolder="scheduler")
        val_vis_pairs = pick_validation_pairs(val_pairs, args.num_validation_images)

    if args.use_8bit_adam:
        import bitsandbytes as bnb

        opt_cls = bnb.optim.AdamW8bit
    else:
        opt_cls = torch.optim.AdamW
    optimizer = opt_cls(params, lr=args.learning_rate, betas=(0.9, 0.999), weight_decay=args.adam_weight_decay)
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    transformer, optimizer, train_loader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_loader, lr_scheduler
    )
    unwrapped = accelerator.unwrap_model(transformer)

    # ---------------- 断点续训
    global_step = 0
    if args.resume:
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if ckpts:
            ck = ckpts[-1]
            res_ = set_peft_model_state_dict(unwrapped, load_file(str(ck / "adapter_peft.safetensors")))
            if getattr(res_, "unexpected_keys", None):
                raise RuntimeError(f"加载 LoRA 时出现多余的键: {res_.unexpected_keys[:5]}")
            st = torch.load(ck / "training_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            lr_scheduler.load_state_dict(st["lr_scheduler"])
            global_step = st["global_step"]
            accelerator.print(f"从 {ck} 继续，step={global_step}")
        else:
            accelerator.print("没有找到 checkpoint，从头训练")

    if accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=1))
        accelerator.init_trackers("naiwa-flux2-lora", config={k: v for k, v in vars(args).items() if v is not None})

    ids = make_ids(args.train_batch_size, lat_hw, lat_hw, meta["max_seq_len"], device)
    ids_1 = tuple(t[:1] for t in ids)

    def maybe_validate(step, force=False):
        if not accelerator.is_main_process:
            return
        if args.val_loss_steps > 0 and (force or step % args.val_loss_steps == 0):
            vl = compute_val_loss(unwrapped, val_loader, table, ids_1, device, dtype, accelerator)
            accelerator.log({"val_loss": vl}, step=step)
            accelerator.print(f"[step {step}] val_loss={vl:.5f}")
        if args.validation_steps > 0 and (force or step % args.validation_steps == 0):
            run_validation(args, unwrapped, vae, scheduler, table, val_vis_pairs, step, accelerator, dtype)

    if args.validate_at_start and global_step == 0:
        maybe_validate(0, force=True)
    accelerator.wait_for_everyone()

    # ---------------- 训练循环
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    accelerator.print(
        f"训练样本 {len(train_ds)}，等效 batch {args.train_batch_size * args.gradient_accumulation_steps * accelerator.num_processes}，"
        f"每 epoch {steps_per_epoch} 步，共 {args.max_train_steps} 步（约 {args.max_train_steps / steps_per_epoch:.1f} epoch）"
    )
    progress = tqdm(
        total=args.max_train_steps, initial=global_step, disable=not accelerator.is_local_main_process, desc="train"
    )
    transformer.train()
    seq_len = lat_hw * lat_hw
    t0 = time.time()
    while global_step < args.max_train_steps:
        for batch in train_loader:
            with accelerator.accumulate(transformer):
                x0 = batch["target"].to(device, dtype)
                c = batch["source"].to(device, dtype)
                b = x0.shape[0]
                pe = table.get(batch["prompt_idx"]).to(device, dtype)
                noise = torch.randn_like(x0)
                sig = sample_sigmas(b, args.timestep_sampling, seq_len, device, args.logit_mean, args.logit_std)
                s = sig.view(b, 1, 1, 1).to(dtype)
                xt = (1 - s) * x0 + s * noise
                with accelerator.autocast():
                    v = transformer_forward(transformer, xt, c, sig, pe, *(t[:b] for t in ids))
                loss = F.mse_loss(v.float(), (noise - x0).float())
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(params, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients:
                continue
            global_step += 1
            progress.update(1)
            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "grad_norm": float(grad_norm) if grad_norm is not None else 0.0}
            progress.set_postfix(loss=f"{logs['loss']:.4f}", lr=f"{logs['lr']:.1e}")
            accelerator.log(logs, step=global_step)

            if global_step % args.checkpointing_steps == 0 or global_step == args.max_train_steps:
                if accelerator.is_main_process:
                    ck = out_dir / f"checkpoint-{global_step}"
                    save_lora(unwrapped, ck)
                    torch.save(
                        {
                            "optimizer": optimizer.state_dict(),
                            "lr_scheduler": lr_scheduler.state_dict(),
                            "global_step": global_step,
                        },
                        ck / "training_state.pt",
                    )
                    if args.checkpoints_total_limit:
                        old = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
                        for p_ in old[: -args.checkpoints_total_limit]:
                            shutil.rmtree(p_)
                accelerator.wait_for_everyone()

            maybe_validate(global_step)
            accelerator.wait_for_everyone()
            if global_step >= args.max_train_steps:
                break

    if accelerator.is_main_process:
        save_lora(unwrapped, out_dir / "final")
        accelerator.print(f"训练完成，用时 {(time.time() - t0) / 60:.1f} 分钟，LoRA 保存在 {out_dir / 'final'}")
    accelerator.end_training()


if __name__ == "__main__":
    main()
