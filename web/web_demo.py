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
.naiwa-header {
    padding: 12px 16px;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    margin-bottom: 8px;
}
"""


def build_demo() -> gr.Blocks:
    """构建完整的 Your-own-NaiWa 多标签页 Gradio 应用（便于测试或被外部挂载）。"""
    with gr.Blocks(title="Your-own-NaiWa — 奶蛙指令表情编辑大作业展示系统", css=CUSTOM_CSS) as demo:
        gr.Markdown(
            "# Your-own-NaiWa · 奶蛙表情指令编辑大作业展示系统\n"
            "基于 **FLUX.2-klein-base-4B** 与自研 LoRA（`ledeix/naiwa-flux2-klein-lora`），"
            "输入任意奶蛙表情包与编辑指令，在保持角色外观、材质与场景一致的前提下完成 6 类表情动作编辑。"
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
            with gr.TabItem("1. 单图表情编辑", id="tab_single"):
                single_refs = create_demo_single_edit(function_single_edit)
            with gr.TabItem("2. 六连表情包生成", id="tab_pack"):
                create_demo_sticker_pack(function_sticker_pack)
            with gr.TabItem("3. 基座 vs LoRA 对比", id="tab_compare"):
                create_demo_ab_compare(function_ab_compare)
            with gr.TabItem("4. 训练报告与测试集展示", id="tab_report"):
                create_demo_report_showcase(function_report_browser)
            with gr.TabItem("5. 预处理与表情包工具箱", id="tab_toolkit"):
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
