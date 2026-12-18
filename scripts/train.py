# 训练 PCB 检测器，固定随机种子以方便对照。
from __future__ import annotations

import argparse
from common import CLAHE_CONFIG, ROOT
from pathlib import Path

from ultralytics import YOLO


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser(description="YOLO PCB 缺陷训练")
    parser.add_argument("--data", default=str(CLAHE_CONFIG))
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=-1, help="-1 自动 batch")
    parser.add_argument("--device", default=0, help="例如 0 或 cpu")
    parser.add_argument("--name", default="PCB_defect_clahe")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    return parser, parser.parse_args(argv)


def main() -> None:
    """训练 PCB 检测器，固定随机种子以方便对照。"""
    parser, args = parse_cli()
    model = YOLO(args.model)
    # 把数据配置、分辨率和训练选项交给训练器。提高分辨率有利于保留小缺陷，但每批显存也随像素数增加。
    results = model.train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(ROOT / "runs" / "01_detection/training"),
        name=args.name,
        seed=args.seed,
        pretrained=True,
        patience=30,
        cos_lr=True,
        # 末段关闭拼接增强，让网络重新适应真实板图布局。观察验证曲线确认是否受益。
        close_mosaic=10,
        plots=True,
        resume=args.resume,
    )
    print(f"训练完成。结果目录: {results.save_dir}")


if __name__ == "__main__":
    main()
