# 生成独立预处理副本，保持原始标注坐标不变。
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import yaml

from common import ROOT, label_dir, load_data_config
from src.data import image_files
from src.preprocessing import apply_preprocessing


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser(description="生成预处理后的 YOLO 数据集")
    parser.add_argument("--data", default=str(ROOT / "configs/PCB_defect.yaml"))
    parser.add_argument("--output", required=True, help="预处理后检测数据集的输出目录")
    parser.add_argument(
        "--method",
        default="clahe",
        choices=[
            "none",
            "gaussian",
            "median",
            "clahe",
            "bilateral",
            "canny",
            "threshold",
            "morphology",
        ],
    )
    return parser, parser.parse_args(argv)


def main() -> None:
    """生成独立预处理副本，保持原始标注坐标不变。"""
    parser, args = parse_cli()
    cfg, root = load_data_config(args.data)
    out_root = Path(args.output).resolve()
    # 输出和原数据目录不能相互包含，防止增强时覆盖原图或重复处理刚生成的文件。
    if out_root == root or root in out_root.parents or out_root in root.parents:
        parser.error("输出目录与原数据目录不能重叠")
    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        source_images = root / cfg[split]
        source_labels = label_dir(source_images, root)
        target_images = out_root / "images" / split
        target_labels = out_root / "labels" / split
        for path in image_files(source_images):
            image = cv2.imread(str(path))
            relative = path.relative_to(source_images)
            dst = target_images / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            if image is None:
                raise ValueError(f"图像解码失败 {path}")
            if not cv2.imwrite(str(dst), apply_preprocessing(image, args.method)):
                raise OSError(dst)
            src_label = source_labels / relative.with_suffix(".txt")
            dst_label = target_labels / relative.with_suffix(".txt")
            dst_label.parent.mkdir(parents=True, exist_ok=True)
            if src_label.exists():
                # 仅改变像素强度时可以复用原框。若改为裁剪、旋转或拼接，框也必须同步变换。
                shutil.copy2(src_label, dst_label)
            else:
                dst_label.touch()
    new_cfg = dict(cfg)
    new_cfg["path"] = str(out_root)
    cfg_path = out_root / "dataset.yaml"
    cfg_path.write_text(
        yaml.safe_dump(new_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    print(f"已生成 {args.method} 数据集: {out_root}\n配置文件: {cfg_path}")


if __name__ == "__main__":
    main()
