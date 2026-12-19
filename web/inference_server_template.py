# -*- coding: utf-8 -*-
"""独立 GPU 推理服务参考模板（FastAPI），配套 ``RemoteHTTPBackend`` 使用。

说明：
- 本文件**仅作为接口接入模板保留**，当前阶段无需启动部署；
- 当需要将网页前端（CPU）与模型推理（24GB/12GB GPU 云服务器）分离部署时，
  可在 GPU 服务器上运行：
      NAIWA_BACKEND=local uvicorn inference_server_template:app --host 0.0.0.0 --port 8000
  然后在前端机上运行：
      NAIWA_BACKEND=remote NAIWA_API_URL=http://<GPU服务器IP>:8000 python web_demo.py
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from model_interface import (
    EditRequest,
    create_backend,
    decode_image_base64,
    encode_image_base64,
)

app = FastAPI(
    title="Your-own-NaiWa Inference API",
    version="1.0.0",
    description="FLUX.2-klein-base-4B + NaiWa LoRA 标准化 HTTP 推理接口。",
)

_EXPECTED_KEY = os.getenv("NAIWA_API_KEY", "").strip()
_BACKEND = create_backend(os.getenv("NAIWA_SERVER_BACKEND") or os.getenv("NAIWA_BACKEND", "local"))


def _verify_auth(authorization: str | None) -> None:
    if not _EXPECTED_KEY:
        return
    if authorization != f"Bearer {_EXPECTED_KEY}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")


class EditPayload(BaseModel):
    image_base64: str = Field(..., description="PNG/JPEG 图像的 Base64 编码")
    prompt: str = Field(..., min_length=1, description="编辑指令")
    edit_key: str | None = Field(default=None, description="可选预设类型，如 01-laugh")
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    steps: int = Field(default=50, ge=1, le=100)
    guidance_scale: float = Field(default=4.0, ge=0.5, le=15.0)
    lora_scale: float = Field(default=1.0, ge=0.0, le=2.0)
    resolution: int = Field(default=768)
    checkpoint: str = Field(default="checkpoint-2000")
    use_lora: bool = Field(default=True)
    preprocess_square: bool = Field(default=True)
    extra: dict[str, Any] = Field(default_factory=dict)


@app.get("/health")
def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _verify_auth(authorization)
    status = _BACKEND.health_check()
    return {
        "backend_name": status.backend_name,
        "mode": status.mode,
        "ready": status.ready,
        "is_mock": status.is_mock,
        "model_id": status.model_id,
        "lora_id": status.lora_id,
        "device": status.device,
        "details": status.details,
    }


@app.post("/v1/edit")
def edit_endpoint(payload: EditPayload, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _verify_auth(authorization)
    try:
        img = decode_image_base64(payload.image_base64)
        req = EditRequest(
            image=img,
            prompt=payload.prompt,
            edit_key=payload.edit_key,
            seed=payload.seed,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            lora_scale=payload.lora_scale,
            resolution=payload.resolution,
            checkpoint=payload.checkpoint,
            use_lora=payload.use_lora,
            preprocess_square=payload.preprocess_square,
            extra=payload.extra,
        )
        res = _BACKEND.edit_image(req)
        return {
            "image_base64": encode_image_base64(res.image),
            "prompt_used": res.prompt_used,
            "seed": res.seed,
            "elapsed_seconds": res.elapsed_seconds,
            "backend_name": res.backend_name,
            "is_mock": res.is_mock,
            "metadata": res.metadata,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/compare")
def compare_endpoint(payload: EditPayload, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _verify_auth(authorization)
    try:
        img = decode_image_base64(payload.image_base64)
        req = EditRequest(
            image=img,
            prompt=payload.prompt,
            edit_key=payload.edit_key,
            seed=payload.seed,
            steps=payload.steps,
            guidance_scale=payload.guidance_scale,
            lora_scale=payload.lora_scale,
            resolution=payload.resolution,
            checkpoint=payload.checkpoint,
            use_lora=True,
            preprocess_square=payload.preprocess_square,
            extra=payload.extra,
        )
        res = _BACKEND.compare_base_vs_lora(req)
        return {
            "base_image_base64": encode_image_base64(res.base_image),
            "lora_image_base64": encode_image_base64(res.lora_image),
            "prompt_used": res.prompt_used,
            "seed": res.seed,
            "elapsed_seconds": res.elapsed_seconds,
            "backend_name": res.backend_name,
            "is_mock": res.is_mock,
            "metadata": res.metadata,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
