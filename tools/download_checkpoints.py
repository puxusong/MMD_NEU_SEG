"""预下载预训练权重到 checkpoints/，避免训练时在线拉取过慢。"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

WEIGHTS = {
    "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth": (
        "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/"
        "mask_rcnn_r50_fpn_1x_coco/"
        "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth"
    ),
    "mask_rcnn_r101_fpn_1x_coco_20200204-1efe0ed5.pth": (
        "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/"
        "mask_rcnn_r101_fpn_1x_coco/"
        "mask_rcnn_r101_fpn_1x_coco_20200204-1efe0ed5.pth"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--proxy", default=None, help="如 http://127.0.0.1:10809")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.proxy:
        proxy = urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy})
        urllib.request.install_opener(urllib.request.build_opener(proxy))

    for name, url in WEIGHTS.items():
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"[skip] already exists: {dest} ({dest.stat().st_size} bytes)")
            continue
        print(f"[download] {url}")
        print(f"       -> {dest}")
        urllib.request.urlretrieve(url, dest)
        print(f"[done] {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()
