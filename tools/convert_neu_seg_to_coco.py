"""
将 NEU-SEG 语义分割 mask 转为 MMDetection 可用的 COCO 实例分割标注。

按连通域拆分实例：同一类别的每个连通区域视为一个 instance。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

CLASS_NAMES = {
    1: "inclusion",
    2: "patches",
    3: "scratches",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEU-SEG -> COCO 转换")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="Datesets",
        help="数据集根目录（含 img_dir / ann_dir）",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="要转换的划分",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="Datesets/annotations",
        help="COCO json 输出目录",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=1,
        help="过滤过小连通域的最小像素面积",
    )
    return parser.parse_args()


def mask_to_rle(binary: np.ndarray) -> dict:
    """转为 COCO RLE（counts 为 utf-8 字符串）。"""
    try:
        from pycocotools import mask as mask_util
    except ImportError as exc:
        raise ImportError(
            "转换需要 pycocotools，请先安装: pip install pycocotools"
        ) from exc

    rle = mask_util.encode(np.asfortranarray(binary.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def extract_instances(
    mask: np.ndarray,
    min_area: int,
) -> List[Tuple[int, np.ndarray, List[float], float]]:
    """
    返回列表: (category_id, binary_mask, bbox_xywh, area)
    """
    instances = []
    for class_id in sorted(CLASS_NAMES.keys()):
        binary = (mask == class_id).astype(np.uint8)
        if binary.sum() == 0:
            continue
        num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        for label_id in range(1, num_labels):
            inst = (labels == label_id).astype(np.uint8)
            area = float(inst.sum())
            if area < min_area:
                continue
            ys, xs = np.where(inst > 0)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            bbox = [
                float(x_min),
                float(y_min),
                float(x_max - x_min + 1),
                float(y_max - y_min + 1),
            ]
            instances.append((class_id, inst, bbox, area))
    return instances


def convert_split(
    dataset_root: Path,
    split: str,
    out_dir: Path,
    min_area: int,
) -> Path:
    img_dir = dataset_root / "img_dir" / split
    ann_dir = dataset_root / "ann_dir" / split
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(f"缺少划分目录: {img_dir} 或 {ann_dir}")

    images: List[dict] = []
    annotations: List[dict] = []
    categories = [
        {"id": cid, "name": name, "supercategory": "defect"}
        for cid, name in CLASS_NAMES.items()
    ]

    img_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    ann_id = 1
    skipped_empty = 0

    for image_id, img_path in enumerate(tqdm(img_files, desc=f"convert-{split}"), start=1):
        mask_path = ann_dir / f"{img_path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"缺少 mask: {mask_path}")

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if img is None or mask is None:
            raise RuntimeError(f"无法读取: {img_path} / {mask_path}")
        if mask.ndim == 3:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

        h, w = img.shape[:2]
        if mask.shape[:2] != (h, w):
            raise ValueError(f"尺寸不一致: {img_path.name} vs {mask_path.name}")

        images.append(
            {
                "id": image_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            }
        )

        instances = extract_instances(mask, min_area=min_area)
        if not instances:
            skipped_empty += 1
            continue

        for class_id, binary, bbox, area in instances:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                    "segmentation": mask_to_rle(binary),
                }
            )
            ann_id += 1

    coco = {
        "info": {
            "description": "NEU-SEG instance segmentation (from semantic masks)",
            "version": "1.0",
            "year": 2026,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"instances_{split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f)

    print(
        f"[{split}] images={len(images)}, instances={len(annotations)}, "
        f"empty_images={skipped_empty}, saved={out_path}"
    )
    return out_path


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)

    summary: Dict[str, str] = {}
    for split in args.splits:
        out_path = convert_split(dataset_root, split, out_dir, args.min_area)
        summary[split] = str(out_path)

    meta_path = out_dir / "conversion_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "classes": CLASS_NAMES,
                "outputs": summary,
                "note": "category_id 与 mask 像素值一致: 1/2/3",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"完成。元信息: {meta_path}")


if __name__ == "__main__":
    main()
