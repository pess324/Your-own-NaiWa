# -*- coding: utf-8 -*-
"""Your-own-NaiWa Gradio 展示网站零 GPU 自动化自检脚本。

运行方式（在 Gradio 4.44.1 环境中）：
    cd web
    python test_web_app.py
"""

from __future__ import annotations

import json
import os
import sys
import unittest
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

WEB_DIR = Path(__file__).resolve().parent
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from functions import (  # noqa: E402
    VALIDATION_STEPS,
    function_ab_compare,
    function_image_toolkit,
    function_report_browser,
    function_single_edit,
    function_sticker_pack,
    get_backend_status_markdown,
    load_sample_image,
)
from model_interface import (  # noqa: E402
    CANONICAL_PROMPTS,
    EDIT_KEYS,
    BackendStatus,
    EditRequest,
    EditResult,
    MockNaiWaBackend,
    NaiWaModelBackend,
    create_backend,
    register_backend,
    reset_active_backend,
    resolve_prompt,
    set_active_backend,
    to_square,
    validate_request,
)
from web_demo import build_demo  # noqa: E402


class TestNaiWaWebApp(unittest.TestCase):
    def setUp(self) -> None:
        set_active_backend(MockNaiWaBackend())

    def tearDown(self) -> None:
        reset_active_backend()

    def test_to_square_rgb_and_rgba(self) -> None:
        # 非正方形 RGB
        rect = Image.new("RGB", (400, 200), (20, 120, 80))
        sq = to_square(rect, size=768, padding_ratio=0.05)
        self.assertEqual(sq.size, (768, 768))
        self.assertEqual(sq.mode, "RGB")
        # 顶边留白区域应为白色
        self.assertEqual(sq.getpixel((10, 10)), (255, 255, 255))

        # 透明背景 RGBA 应正确合成到白底而非变黑
        rgba = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
        for x in range(100, 200):
            for y in range(100, 200):
                rgba.putpixel((x, y), (255, 200, 50, 255))
        sq_rgba = to_square(rgba, size=512)
        self.assertEqual(sq_rgba.getpixel((5, 5)), (255, 255, 255))
        self.assertEqual(sq_rgba.getpixel((256, 256)), (255, 200, 50))

    def test_prompt_resolution_and_validation(self) -> None:
        prompt, key = resolve_prompt("01-laugh", "")
        self.assertEqual(prompt, CANONICAL_PROMPTS["01-laugh"])
        self.assertEqual(key, "01-laugh")

        custom, matched = resolve_prompt("01-laugh", "让它哭")
        self.assertEqual(custom, "让它哭")
        self.assertEqual(matched, "03-sad-tears")

        img = Image.new("RGB", (256, 256), (255, 255, 255))
        with self.assertRaises(ValueError):
            validate_request(EditRequest(image=img, prompt="test", resolution=300))
        with self.assertRaises(ValueError):
            validate_request(EditRequest(image=img, prompt="test", steps=0))
        with self.assertRaises(ValueError):
            validate_request(EditRequest(image=img, prompt="test", checkpoint="unknown"))

    def test_single_edit_builtin_and_custom(self) -> None:
        sample = load_sample_image("frog_057_p029_s01")
        self.assertIsNotNone(sample)
        prep, out, diff, md = function_single_edit(
            sample,
            "01-laugh",
            "",
            "checkpoint-2000",
            1.0,
            50,
            4.0,
            768,
            42,
            True,
            0.0,
        )
        self.assertEqual(prep.shape, (768, 768, 3))
        self.assertEqual(out.shape, (768, 768, 3))
        self.assertEqual(diff.shape, (768, 768, 3))
        self.assertIn("真实预计算生成结果", md)

        # 自定义图片应走占位预览路径
        custom_img = np.full((320, 480, 3), 240, dtype=np.uint8)
        custom_img[80:240, 140:340] = (230, 190, 60)
        prep2, out2, diff2, md2 = function_single_edit(
            custom_img,
            "06-surprised",
            "自定义自由测试指令",
            "checkpoint-2000",
            0.8,
            28,
            4.0,
            512,
            7,
            True,
            0.05,
        )
        self.assertEqual(prep2.shape, (512, 512, 3))
        self.assertEqual(out2.shape, (512, 512, 3))
        self.assertEqual(diff2.shape, (512, 512, 3))
        self.assertIn("占位预览", md2)

        with self.assertRaises(gr.Error):
            function_single_edit(None, "01-laugh")

    def test_sticker_pack_and_zip_export(self) -> None:
        sample = load_sample_image("frog_130_p113_s06")
        gallery, sheet, zip_path, status_md = function_sticker_pack(
            sample,
            list(EDIT_KEYS),
            "checkpoint-2000",
            1.0,
            28,
            4.0,
            512,
            0,
            True,
            0.0,
        )
        try:
            self.assertEqual(len(gallery), 6)
            self.assertEqual(sheet.ndim, 3)
            self.assertTrue(Path(zip_path).is_file())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("contact_sheet.png", names)
                self.assertIn("manifest.json", names)
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(len(manifest["items"]), 6)
            self.assertIn("6", status_md)
        finally:
            if os.path.exists(zip_path):
                os.remove(zip_path)

    def test_ab_compare(self) -> None:
        sample = load_sample_image("frog_184_p119_s06")
        src, base, lora, heatmap, md = function_ab_compare(
            sample,
            "02-happy-tears",
            "",
            "checkpoint-2000",
            1.0,
            50,
            4.0,
            768,
            123,
            True,
            0.0,
        )
        for arr in (src, base, lora, heatmap):
            self.assertEqual(arr.shape, (768, 768, 3))
        self.assertIn("LoRA vs 原模型", md)
        # 内置样例中 Base 与 LoRA 应有实际像素差异
        self.assertGreater(float(np.mean(np.abs(base.astype(float) - lora.astype(float)))), 1.0)

    def test_report_browser_assets(self) -> None:
        src, gt, base, lora, group_grid, md = function_report_browser(
            "single", edit_key="04-thinking", sample_id="frog_125_p113_s01"
        )
        for arr in (src, gt, base, lora, group_grid):
            self.assertIsNotNone(arr)
            self.assertEqual(arr.ndim, 3)
        self.assertIn("盘腿比嘘奶蛙", md)

        for step in VALIDATION_STEPS:
            grid, step_md = function_report_browser("validation_grid", step=step)
            self.assertIsNotNone(grid)
            self.assertIn(f"step_{step:06d}.jpg", step_md)

        fig1, fig2, fig3, overview = function_report_browser("figures")
        for arr in (fig1, fig2, fig3, overview):
            self.assertIsNotNone(arr)

    def test_image_toolkit_preprocess_and_caption(self) -> None:
        rgba = np.zeros((240, 360, 4), dtype=np.uint8)
        rgba[60:180, 100:260] = (245, 200, 60, 255)
        out_prep, info_md = function_image_toolkit(
            "preprocess",
            rgba,
            resolution=768,
            padding_ratio=0.1,
            bg_choice="纯白 (#FFFFFF · 推荐)",
            auto_trim=True,
        )
        self.assertEqual(out_prep.shape, (768, 768, 3))
        self.assertIn("自动去边", info_md)

        out_cap, png_path, cap_md = function_image_toolkit(
            "caption",
            out_prep,
            top_text="真的假的",
            bottom_text="哈哈哈哈",
            font_size=54,
            style_choice="白字黑描边（经典表情包）",
            stroke_width=4,
            export_size=240,
        )
        try:
            self.assertEqual(out_cap.shape, (240, 240, 3))
            self.assertTrue(Path(png_path).is_file())
            self.assertIn("240×240", cap_md)
        finally:
            if os.path.exists(png_path):
                os.remove(png_path)

    def test_custom_backend_registration_and_injection(self) -> None:
        class DummyBackend(NaiWaModelBackend):
            backend_name = "dummy_test"

            def health_check(self) -> BackendStatus:
                return BackendStatus(
                    backend_name=self.backend_name,
                    mode="custom",
                    ready=True,
                    is_mock=False,
                    model_id="dummy-base",
                    lora_id="dummy-lora",
                    device="cuda:0",
                    details="ok",
                )

            def edit_image(self, request: EditRequest) -> EditResult:
                prep = to_square(request.image, size=request.resolution)
                flipped = prep.transpose(Image.FLIP_LEFT_RIGHT)
                return EditResult(
                    image=flipped,
                    preprocessed_input=prep,
                    prompt_used=request.prompt,
                    seed=request.seed,
                    elapsed_seconds=0.01,
                    backend_name=self.backend_name,
                    is_mock=False,
                    metadata={"custom": True},
                )

        register_backend("dummy_test", DummyBackend)
        set_active_backend(create_backend("dummy_test"))
        banner = get_backend_status_markdown()
        self.assertIn("dummy_test", banner)
        self.assertIn("已接入真实推理后端", banner)

        sample = load_sample_image("frog_057_p029_s01")
        _, out, _, md = function_single_edit(sample, "01-laugh", "", "checkpoint-2000", 1.0, 28, 4.0, 512, 1, True, 0.0)
        self.assertEqual(out.shape, (512, 512, 3))
        self.assertIn("dummy_test", md)

    def test_gradio_blocks_build_and_api_names(self) -> None:
        demo = build_demo()
        self.assertIsInstance(demo, gr.Blocks)
        config = demo.get_config_file()
        api_names = {
            dep.get("api_name")
            for dep in config.get("dependencies", [])
            if isinstance(dep.get("api_name"), str)
        }
        expected = {
            "backend_health",
            "single_edit",
            "generate_sticker_pack",
            "compare_base_lora",
            "browse_report_sample",
            "browse_validation_step",
            "preprocess_to_square",
            "render_sticker_caption",
        }
        self.assertTrue(expected.issubset(api_names), f"Missing API names: {expected - api_names}")

    def test_remote_server_template_contract(self) -> None:
        """使用 FastAPI TestClient 验证 inference_server_template 的 /health /v1/edit /v1/compare 协议。"""
        from fastapi.testclient import TestClient

        os.environ["NAIWA_SERVER_BACKEND"] = "mock"
        import inference_server_template as srv

        srv._BACKEND = MockNaiWaBackend()
        srv._EXPECTED_KEY = "unit-test-key"
        client = TestClient(srv.app)

        # 未带鉴权应返回 401
        self.assertEqual(client.get("/health").status_code, 401)

        headers = {"Authorization": "Bearer unit-test-key"}
        r_health = client.get("/health", headers=headers)
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["ready"])

        from model_interface import encode_image_base64

        sample_img = Image.fromarray(load_sample_image("frog_057_p029_s01"))
        payload = {
            "image_base64": encode_image_base64(sample_img),
            "prompt": CANONICAL_PROMPTS["01-laugh"],
            "edit_key": "01-laugh",
            "seed": 42,
            "steps": 28,
            "guidance_scale": 4.0,
            "lora_scale": 1.0,
            "resolution": 512,
            "checkpoint": "checkpoint-2000",
            "use_lora": True,
            "preprocess_square": True,
        }
        r_edit = client.post("/v1/edit", json=payload, headers=headers)
        self.assertEqual(r_edit.status_code, 200)
        self.assertIn("image_base64", r_edit.json())

        r_cmp = client.post("/v1/compare", json=payload, headers=headers)
        self.assertEqual(r_cmp.status_code, 200)
        body = r_cmp.json()
        self.assertIn("base_image_base64", body)
        self.assertIn("lora_image_base64", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
