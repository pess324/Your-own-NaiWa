"""FLUX.2 klein 的 latent / 位置编码 / 时间步工具函数。

全部复用 diffusers Flux2KleinPipeline 的静态方法，保证训练时的数据路径与推理 pipeline 完全一致：
  VAE encode(mode) -> 2x2 patchify (32ch -> 128ch) -> BN 归一化 -> pack 成 token 序列
  目标图 token 的位置 id 为 (t=0, h, w, l=0)，参考图 token 的 t=10，二者沿序列维拼接后送入 transformer。
"""

from __future__ import annotations

import math

import torch
from diffusers import Flux2KleinPipeline
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

P = Flux2KleinPipeline


def bn_stats(vae, device, dtype):
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, dtype)
    return mean, std


@torch.no_grad()
def encode_images(vae, pixels: torch.Tensor) -> torch.Tensor:
    """pixels: (B,3,H,W) in [-1,1] -> 归一化后的 patchified latent (B,128,H/16,W/16)。

    与 Flux2KleinPipeline._encode_vae_image 相同（取 latent 分布的 mode）。
    """
    latents = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.mode()
    latents = P._patchify_latents(latents)
    mean, std = bn_stats(vae, latents.device, latents.dtype)
    return (latents - mean) / std


def make_ids(batch_size: int, latent_h: int, latent_w: int, text_len: int, device):
    """返回 (目标图 ids, 参考图 ids, 文本 ids)，形状分别为 (B,h*w,4)、(B,h*w,4)、(B,L,4)。"""
    dummy = torch.zeros(1, 1, latent_h, latent_w)
    tgt_ids = P._prepare_latent_ids(dummy)  # t=0
    ref_ids = P._prepare_image_ids([dummy])  # t=10（第 1 张参考图）
    txt_ids = P._prepare_text_ids(torch.zeros(1, text_len, 1))
    expand = lambda x: x.expand(batch_size, -1, -1).to(device)  # noqa: E731
    return expand(tgt_ids), expand(ref_ids), expand(txt_ids)


def shift_sigmas(sigmas: torch.Tensor, mu: float) -> torch.Tensor:
    """与调度器 time_shift_type='exponential' 相同的时间偏移。"""
    return math.exp(mu) / (math.exp(mu) + (1.0 / sigmas - 1.0))


def sample_sigmas(
    batch_size: int,
    scheme: str,
    image_seq_len: int,
    device,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """采样训练用噪声强度 sigma ∈ (0,1)。

    - shift:        u~U(0,1) 再做与推理相同的分辨率相关偏移（mu 按 50 步推理计算），
                    使训练时间步分布与推理时一致（偏向高噪声，利于学习动作/构图变化）。
    - uniform:      u~U(0,1)。
    - logit_normal: u=sigmoid(N(mean,std))（SD3 风格）。
    """
    if scheme == "logit_normal":
        u = torch.sigmoid(torch.randn(batch_size, generator=generator) * logit_std + logit_mean)
    else:
        u = torch.rand(batch_size, generator=generator)
    u = u.clamp(1e-3, 1 - 1e-3)
    if scheme == "shift":
        u = shift_sigmas(u, compute_empirical_mu(image_seq_len, num_steps=50))
    elif scheme not in ("uniform", "logit_normal"):
        raise ValueError(f"未知的 timestep 采样方式: {scheme}")
    return u.to(device)


def transformer_forward(transformer, noisy, ref, sigmas, prompt_embeds, tgt_ids, ref_ids, txt_ids):
    """noisy/ref: (B,128,h,w) -> 预测速度场 (B,128,h,w)，只保留目标图 token 的输出。"""
    b, c, h, w = noisy.shape
    x = torch.cat([P._pack_latents(noisy), P._pack_latents(ref)], dim=1)
    img_ids = torch.cat([tgt_ids, ref_ids], dim=1)
    pred = transformer(
        hidden_states=x,
        timestep=sigmas.to(x.dtype),  # pipeline 中为 t/1000，t = sigma*1000
        guidance=None,
        encoder_hidden_states=prompt_embeds,
        txt_ids=txt_ids,
        img_ids=img_ids,
        return_dict=False,
    )[0]
    pred = pred[:, : h * w]
    return pred.transpose(1, 2).reshape(b, c, h, w)  # pack 的逆运算（行优先）
