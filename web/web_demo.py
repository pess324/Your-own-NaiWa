# -*- coding: utf-8 -*-
"""Your-own-NaiWa 图像处理大作业展示网站入口（Gradio 4.44.1）。

结构对齐 Wang-Zekai/PKU-image-processing-2026fall/web_demo.py，默认以
``--backend mock`` 零 GPU 演示模式启动；部署真实模型时只需通过命令行或环境变量
切换到 ``local``（单机 GPU）或 ``remote``（远程推理 API），无需修改任何前端代码。

运行示例：
    python web_demo.py                                # 默认 mock 模式，127.0.0.1:8088
    python web_demo.py --backend local                # 单机 GPU 直连 FLUX.2-klein + LoRA
    python web_demo.py --backend remote --api-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import os

import gradio as gr

from functions import (
    function_ab_compare,
    function_image_toolkit,
    function_report_browser,
    function_single_edit,
    function_sticker_pack,
    get_backend_status_markdown,
)
from model_interface import create_backend, list_backends, set_active_backend
from UI import (
    create_demo_ab_compare,
    create_demo_image_toolkit,
    create_demo_report_showcase,
    create_demo_single_edit,
    create_demo_sticker_pack,
)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1400px !important;
    --body-background-fill: #fff5cc;
    --block-background-fill: #fffdf5;
    --input-background-fill: #fffef9;
    --block-radius: 18px;
    --block-border-color: #eadbac;
    --block-shadow: 0 5px 20px rgba(126, 85, 14, .06);
    --button-primary-background-fill: #f5bc25;
    --button-primary-background-fill-hover: #e6a80e;
    --button-primary-text-color: #3f2c12;
    font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif;
}
body {
    background: radial-gradient(ellipse at 0% 0%, #ffe27a 0, transparent 45%),
                radial-gradient(ellipse at 100% 60%, #ffedaa 0, transparent 50%), #fff8df;
    background-attachment: fixed;
}
.gradio-container { background: radial-gradient(ellipse at 0% 0%, #ffe58a 0, transparent 50%), #fff5d1 !important; padding: 20px !important; min-height: 100vh; }
.gradio-container .prose { color: #49381f; }

.naiwa-hero {
    position: relative;
    overflow: hidden;
    padding: 34px 38px;
    margin: 12px 0 18px;
    border-radius: 26px;
    color: #493016;
    background: radial-gradient(circle at 92% 10%, #fff5b9 0, transparent 35%),
                linear-gradient(115deg, #ffdc59, #ffeb99);
    border: 1px solid #f0ce65;
    box-shadow: 0 12px 32px rgba(153, 103, 8, .12);
}
.naiwa-hero h1 {
    font-size: clamp(28px, 4vw, 46px);
    font-weight: 750;
    letter-spacing: -1.5px;
    color: #4c3417;
    line-height: 1.15;
    margin: 0 0 12px;
}
.naiwa-hero p { color: #6d5025; max-width: 720px; margin: 0; line-height: 1.8; }
.naiwa-hero strong { color: #79520d; font-weight: 600; }
.naiwa-header {
    padding: 14px 18px;
    border-radius: 18px;
    border: 1px solid var(--block-border-color);
    background: var(--block-background-fill);
    margin-bottom: 14px;
}
.naiwa-header .prose p { margin: 4px 0; }
.gradio-container .tab-nav {
    gap: 5px;
    padding: 6px;
    margin-bottom: 20px;
    border: 1px solid var(--block-border-color);
    background: var(--block-background-fill);
    border-radius: 16px;
    flex-wrap: wrap;
}
.gradio-container .tab-nav button {
    border: 0 !important;
    border-radius: 11px !important;
    padding: 11px 17px;
    transition: background .18s ease, color .18s ease;
}
.gradio-container .tab-nav button.selected {
    background: #f5bc25 !important;
    color: #493016 !important;
    box-shadow: 0 3px 8px rgba(153, 103, 8, .15);
}
.gradio-container button.primary {
    border: 0;
    border-radius: 12px;
    min-height: 44px;
    box-shadow: 0 4px 10px rgba(153, 103, 8, .14);
    transition: transform .15s ease, box-shadow .15s ease;
}
.gradio-container button.primary:hover { transform: translateY(-1px); box-shadow: 0 6px 14px rgba(153, 103, 8, .22); }
.gradio-container button:focus-visible { outline: 3px solid #d79d17; outline-offset: 3px; }
.gradio-container .prose h2 { letter-spacing: -.4px; margin-top: 8px; }
.gradio-container .gallery-item { border-radius: 12px !important; }
.gradio-container input[type=range] { accent-color: #d49b0e; }
.dark .gradio-container { --body-background-fill: #241d13; --block-background-fill: #30271a; --input-background-fill: #392f20; --block-border-color: #635033; }
.dark .gradio-container .prose { color: #f3e5c3; }
.dark body, body.dark { background: #241d13; }
@media (max-width: 700px) {
    .naiwa-hero { padding: 25px 22px; border-radius: 20px; }
    .naiwa-header { padding: 10px; }
    .gradio-container .tab-nav button { padding: 9px 11px; font-size: 13px; }
}
@media (prefers-reduced-motion: reduce) {
    .gradio-container button { transition: none !important; transform: none !important; }
}
"""


def build_demo() -> gr.Blocks:
    """构建完整的 Your-own-NaiWa 多标签页 Gradio 应用（便于测试或被外部挂载）。"""
    with gr.Blocks(title="Your-own-NaiWa — 奶蛙指令表情编辑大作业展示系统", css=CUSTOM_CSS,
        theme=gr.themes.Soft(primary_hue="amber", secondary_hue="yellow", neutral_hue="stone"),
        js="""() => {
            if (!new URLSearchParams(window.location.search).has('__theme')) {
                document.documentElement.classList.remove('dark');
                document.body.classList.remove('dark');
            }
        }""",
    ) as demo:
        gr.HTML(
            '<header class="naiwa-hero">'
            '<h1>Your-own-NaiWa</h1>'
            '<p><strong>奶蛙表情创作室</strong>　选择角色，切换表情，配上你的心情。<br>'
            '从单张编辑到整套表情包，预览、对比并导出作品。</p>'
            '</header>'
        )
        with gr.Row(elem_classes=["naiwa-header"]):
            with gr.Column(scale=8):
                status_banner = gr.Markdown(get_backend_status_markdown())
            with gr.Column(scale=2, min_width=140):
                refresh_status_btn = gr.Button("刷新后端状态", size="sm")

        refresh_status_btn.click(
            get_backend_status_markdown,
            outputs=[status_banner],
            queue=False,
            api_name="backend_health",
        )

        with gr.Tabs() as main_tabs:
            with gr.TabItem("单图编辑", id="tab_single"):
                single_refs = create_demo_single_edit(function_single_edit)
            with gr.TabItem("六连表情包", id="tab_pack"):
                create_demo_sticker_pack(function_sticker_pack)
            with gr.TabItem("模型对比", id="tab_compare"):
                create_demo_ab_compare(function_ab_compare)
            with gr.TabItem("实验报告", id="tab_report"):
                create_demo_report_showcase(function_report_browser)
            with gr.TabItem("图片工具箱", id="tab_toolkit"):
                toolkit_refs = create_demo_image_toolkit(function_image_toolkit)

        # 跨标签页联动：标准化预处理 -> 单图编辑；单图编辑结果 -> 表情包配字
        def handoff_to_single(image):
            if image is None:
                raise gr.Error("请先在预处理模块生成标准化图像。")
            return image, gr.Tabs(selected="tab_single")

        def handoff_to_caption(image):
            if image is None:
                raise gr.Error("请先生成编辑结果后再发送到配字模块。")
            return image, gr.Tabs(selected="tab_toolkit")

        toolkit_refs["send_to_edit_btn"].click(
            handoff_to_single,
            inputs=[toolkit_refs["prep_output"]],
            outputs=[single_refs["input_image"], main_tabs],
            queue=False,
            api_name=False,
        )
        single_refs["send_to_caption_btn"].click(
            handoff_to_caption,
            inputs=[single_refs["edited_out"]],
            outputs=[toolkit_refs["cap_input"], main_tabs],
            queue=False,
            api_name=False,
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Your-own-NaiWa Gradio 展示网站")
    parser.add_argument(
        "--backend",
        choices=list_backends(),
        default=os.getenv("NAIWA_BACKEND", "mock"),
        help="推理后端模式：mock（默认零 GPU 演示）/ local（单机 GPU）/ remote（远程 HTTP API）",
    )
    parser.add_argument("--api-url", default=None, help="remote 模式下的远程推理服务地址")
    parser.add_argument("--api-key", default=None, help="remote 模式下的 Bearer Token")
    parser.add_argument("--base-model", default=None, help="local 模式下的基座模型 ID 或本地目录")
    parser.add_argument("--lora-model", default=None, help="local 模式下的 LoRA 仓库 ID 或本地目录")
    parser.add_argument("--merged-model", default=None, help="local 模式下的合并权重目录（可选）")
    parser.add_argument("--low-vram", action="store_true", help="local 模式下启用 CPU offload（约 12GB 显存）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（云服务器部署可设为 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8088, help="监听端口（对齐课程模板默认 8088）")
    parser.add_argument("--queue-size", type=int, default=8, help="推理请求最大排队长度")
    parser.add_argument("--share", action="store_true", help="是否开启 Gradio 临时公网链接")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend_kwargs = {}
    if args.backend == "local":
        backend_kwargs = {
            "base_model": args.base_model,
            "lora_model": args.lora_model,
            "merged_model": args.merged_model,
            "low_vram": True if args.low_vram else None,
        }
    elif args.backend == "remote":
        backend_kwargs = {
            "api_url": args.api_url,
            "api_key": args.api_key,
        }

    set_active_backend(create_backend(args.backend, **backend_kwargs))
    demo = build_demo()
    demo.queue(max_size=args.queue_size).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
