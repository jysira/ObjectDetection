# 对输入图像预测并检查结果，确认模型与数据域一致。
from __future__ import annotations

import argparse
from common import WEIGHTS_DIR


import cv2
from ultralytics import YOLO


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser(description="图像/视频/摄像头实时缺陷检测")
    parser.add_argument(
        "--weights", default=str(WEIGHTS_DIR / "best.pt"), help=".pt、.onnx 或 .engine"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="图片/视频路径、目录，或摄像头编号 0",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--device", default=None)
    parser.add_argument("--save", action=argparse.BooleanOptionalAction, default=True)
    return parser, parser.parse_args(argv)


def main() -> None:
    """对输入图像预测并检查结果，确认模型与数据域一致。"""
    parser, args = parse_cli()
    # 纯数字当作摄像头编号，其余交给文件或视频读取器。通过明确指定输入避免处理无关目录。
    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    for result in model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        # 逐个消费预测结果，避免长视频所有帧的结果常驻内存。保存标注图会带来额外写盘开销。
        stream=True,
        save=args.save,
        verbose=False,
    ):
        annotated = result.plot()
        for box in result.boxes:
            cls = int(box.cls[0])
            name = result.names[cls]
            score = float(box.conf[0])
            xyxy = [round(float(v), 1) for v in box.xyxy[0]]
            print(f"Defect: {name}; Confidence: {score:.3f}; BBox: {xyxy}")
        if isinstance(source, int):
            cv2.imshow("Screen defect detection (q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
