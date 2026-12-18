# 核对各划分图像与标签，提前发现文件缺失。
from __future__ import annotations

import argparse
from common import RAW_CONFIG, label_dir, load_data_config
from torch.utils.data import DataLoader

from src.data import DefectDataset, defect_collate


def parse_cli(argv=None):
    """集中解析选项，命令行参数与后续计算分开，便于单独验证默认值。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(RAW_CONFIG))
    parser.add_argument("--imgsz", type=int, default=640)
    return parser, parser.parse_args(argv)


def main() -> None:
    """核对各划分图像与标签，提前发现文件缺失。"""
    parser, args = parse_cli()
    cfg, root = load_data_config(args.data)
    image_dir = root / cfg["train"]
    dataset = DefectDataset(image_dir, label_dir(image_dir, root), args.imgsz)
    images, labels = next(
        iter(DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=defect_collate))
    )
    print(f"Dataset: {len(dataset)} images; batch images: {tuple(images.shape)}")
    print("objects per image:", [len(x) for x in labels])


if __name__ == "__main__":
    main()
