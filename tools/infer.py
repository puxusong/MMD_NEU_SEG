#!/usr/bin/env python
"""单图 / 文件夹推理与可视化。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from mmdet.apis import inference_detector, init_detector
from mmdet.registry import VISUALIZERS
from mmengine.config import Config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer NEU-SEG masks")
    parser.add_argument("config", help="配置文件")
    parser.add_argument("checkpoint", help="权重文件")
    parser.add_argument("inputs", help="图片路径或目录")
    parser.add_argument("--out-dir", default="outputs/infer", help="可视化输出目录")
    parser.add_argument("--score-thr", type=float, default=0.3, help="置信度阈值")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 / cpu")
    return parser.parse_args()


def collect_images(path: Path) -> list:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    if path.is_file():
        return [path]
    return sorted([p for p in path.rglob("*") if p.suffix.lower() in exts])


def main() -> None:
    args = parse_args()
    cfg = Config.fromfile(args.config)
    model = init_detector(cfg, args.checkpoint, device=args.device)

    visualizer = VISUALIZERS.build(model.cfg.visualizer)
    visualizer.dataset_meta = model.dataset_meta

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images = collect_images(Path(args.inputs))
    if not images:
        raise FileNotFoundError(f"未找到图片: {args.inputs}")

    for img_path in images:
        result = inference_detector(model, str(img_path))
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        visualizer.add_datasample(
            name=img_path.stem,
            image=img,
            data_sample=result,
            draw_gt=False,
            pred_score_thr=args.score_thr,
            show=False,
            out_file=str(out_dir / f"{img_path.stem}_pred.jpg"),
        )
        print(f"saved: {out_dir / (img_path.stem + '_pred.jpg')}")

    print(f"完成，共 {len(images)} 张，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
