# 根据指定划分核对模型输出，确保不同实验使用同一参考。
from __future__ import annotations

import argparse
from common import CLAHE_CONFIG, ROOT, WEIGHTS_DIR
import json
from pathlib import Path

from ultralytics import YOLO


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser(description="在 val/test 集上验证 YOLO 模型")
    parser.add_argument("--weights", default=str(WEIGHTS_DIR / "best.pt"))
    parser.add_argument("--data", default=str(CLAHE_CONFIG))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default=None)
    return parser, parser.parse_args(argv)


def main() -> None:
    """根据指定划分核对模型输出，确保不同实验使用同一参考。"""
    parser, args = parse_cli()
    # 验证器根据数据配置和 split 找到目标划分。mAP50 对框偏差较宽容，多阈值 mAP 能进一步揭示定位问题。
    metrics = YOLO(args.weights).val(
        data=str(Path(args.data).resolve()),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs" / "01_detection/evaluation"),
        name=Path(args.weights).stem,
        plots=True,
    )
    result = {
        "precision": round(float(metrics.box.mp), 5),
        "recall": round(float(metrics.box.mr), 5),
        "map50": round(float(metrics.box.map50), 5),
        "map50_95": round(float(metrics.box.map), 5),
        "per_class_map50": [round(float(x), 5) for x in metrics.box.maps],
    }
    out = ROOT / "reports" / "metrics_bilateral.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"指标文件: {out}")


if __name__ == "__main__":
    main()
