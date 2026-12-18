# 导出 ONNX 计算图，便于跨推理后端验证。
from __future__ import annotations

import argparse
from common import WEIGHTS_DIR

from ultralytics import YOLO


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser(description="导出 YOLO 为 ONNX")
    parser.add_argument("--weights", default=str(WEIGHTS_DIR / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default="0")
    return parser, parser.parse_args(argv)


def main() -> None:
    """导出 ONNX 计算图，便于跨推理后端验证。"""
    parser, args = parse_cli()
    # 把训练权重转成可移植的计算图。换后端后先用同一张图比较框坐标和分数，再测速度。
    output = YOLO(args.weights).export(
        format="onnx", imgsz=args.imgsz, dynamic=True, simplify=True, nms=True, device=args.device
    )
    print(f"ONNX 已导出: {output}")


if __name__ == "__main__":
    main()
