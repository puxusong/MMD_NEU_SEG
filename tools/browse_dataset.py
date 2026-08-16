#!/usr/bin/env python
"""浏览转换后的 COCO 数据集，抽查标注是否正确。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from mmdet.registry import DATASETS, VISUALIZERS
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.utils import ProgressBar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Browse NEU-SEG COCO dataset")
    parser.add_argument(
        "--config",
        default="configs/neu_seg/mask-rcnn_r50_fpn_1x_neu_seg.py",
        help="配置文件",
    )
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--out-dir", default="outputs/browse_dataset")
    parser.add_argument("--num", type=int, default=20, help="可视化数量")
    parser.add_argument("--not-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    register_all_modules()
    cfg = Config.fromfile(args.config)

    if args.split == "train":
        dataset_cfg = cfg.train_dataloader.dataset
    elif args.split == "val":
        dataset_cfg = cfg.val_dataloader.dataset
    else:
        dataset_cfg = cfg.test_dataloader.dataset

    # 浏览时需要加载 GT，不走 test_mode 的纯图路径
    dataset_cfg = dataset_cfg.copy()
    dataset_cfg.test_mode = False
    dataset_cfg.pipeline = [
        dict(type="LoadImageFromFile", backend_args=None),
        dict(type="LoadAnnotations", with_bbox=True, with_mask=True),
        dict(type="Resize", scale=(512, 512), keep_ratio=True),
        dict(type="PackDetInputs"),
    ]

    dataset = DATASETS.build(dataset_cfg)
    visualizer = VISUALIZERS.build(cfg.visualizer)
    visualizer.dataset_meta = dataset.metainfo

    out_dir = Path(args.out_dir) / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(args.num, len(dataset))
    progress = ProgressBar(n)
    for i in range(n):
        item = dataset[i]
        img = item["inputs"].permute(1, 2, 0).numpy()
        img = img[..., [2, 1, 0]]  # RGB for visualizer
        data_sample = item["data_samples"]
        out_file = str(out_dir / f"{i:04d}.jpg")
        visualizer.add_datasample(
            name=f"sample_{i}",
            image=img.astype(np.uint8),
            data_sample=data_sample,
            draw_pred=False,
            show=not args.not_show,
            out_file=out_file,
        )
        progress.update()

    print(f"已保存 {n} 张到 {out_dir}")


if __name__ == "__main__":
    main()
