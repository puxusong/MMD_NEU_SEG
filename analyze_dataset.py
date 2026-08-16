"""
NEU-SEG 数据集质量分析脚本。

默认分析 Datesets/data（imgs + masks），也可指定已划分的 img_dir / ann_dir。
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

# NEU-SEG 常见类别映射（可按实际标注调整）
DEFAULT_CLASS_NAMES = {
    0: "background",
    1: "inclusion",
    2: "patches",
    3: "scratches",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_EXTS = {".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NEU-SEG 数据集质量分析")
    parser.add_argument(
        "--data-root",
        type=str,
        default="Datesets/data",
        help="原始数据根目录（含 imgs / masks），默认 Datesets/data",
    )
    parser.add_argument(
        "--img-dir",
        type=str,
        default=None,
        help="可选：指定图片目录（覆盖 data-root/imgs）",
    )
    parser.add_argument(
        "--mask-dir",
        type=str,
        default=None,
        help="可选：指定 mask 目录（覆盖 data-root/masks）",
    )
    parser.add_argument(
        "--split-root",
        type=str,
        default=None,
        help="可选：分析划分数据，如 Datesets（需含 img_dir/{train,val,test} 与 ann_dir/...）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="analysis_results",
        help="分析结果与图表输出目录",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="保存分布直方图（需要 matplotlib）",
    )
    parser.add_argument(
        "--class-names",
        type=str,
        default=None,
        help='自定义类别名，JSON 格式，如 \'{"1":"inclusion","2":"patches","3":"scratches"}\'',
    )
    return parser.parse_args()


def list_files(directory: Path, exts: set) -> Dict[str, Path]:
    """返回 stem -> path 映射；同名多后缀时保留首次遇到的文件。"""
    mapping: Dict[str, Path] = {}
    if not directory.exists():
        return mapping
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in exts:
            continue
        if path.name.startswith("."):
            continue
        stem = path.stem
        if stem not in mapping:
            mapping[stem] = path
    return mapping


def class_name(cid: int, names: Dict[int, str]) -> str:
    return names.get(cid, f"class_{cid}")


def connected_components(binary: np.ndarray) -> Tuple[int, List[int]]:
    """返回连通域数量（不含背景）及各实例像素面积列表。"""
    num, labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    areas: List[int] = []
    for label_id in range(1, num):
        areas.append(int((labels == label_id).sum()))
    return max(num - 1, 0), areas


def analyze_pair(
    img_path: Path,
    mask_path: Path,
    class_names: Dict[int, str],
) -> dict:
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    result = {
        "stem": img_path.stem,
        "img_path": str(img_path),
        "mask_path": str(mask_path),
        "img_readable": img is not None,
        "mask_readable": mask is not None,
        "size_match": False,
        "empty_mask": False,
        "image_size": None,
        "mask_shape": None,
        "classes_present": [],
        "pixel_counts": {},
        "defect_pixel_ratio": 0.0,
        "instance_count": 0,
        "instance_areas": [],
        "instance_by_class": {},
    }

    if img is None or mask is None:
        return result

    if mask.ndim == 3:
        # 若误读为彩色，取单通道
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    h, w = img.shape[:2]
    result["image_size"] = (w, h)
    result["mask_shape"] = tuple(mask.shape)
    result["size_match"] = mask.shape[:2] == (h, w)

    unique_ids = [int(v) for v in np.unique(mask)]
    pixel_counts = {cid: int((mask == cid).sum()) for cid in unique_ids}
    result["pixel_counts"] = pixel_counts
    result["classes_present"] = [cid for cid in unique_ids if cid > 0]

    total_pixels = h * w
    defect_pixels = int((mask > 0).sum())
    result["empty_mask"] = defect_pixels == 0
    result["defect_pixel_ratio"] = float(defect_pixels / total_pixels) if total_pixels else 0.0

    # 按类别分别统计连通域实例
    instance_areas: List[int] = []
    instance_by_class: Dict[int, List[int]] = {}
    total_instances = 0
    for cid in result["classes_present"]:
        binary = (mask == cid).astype(np.uint8)
        n, areas = connected_components(binary)
        instance_by_class[cid] = areas
        instance_areas.extend(areas)
        total_instances += n

    result["instance_count"] = total_instances
    result["instance_areas"] = instance_areas
    result["instance_by_class"] = {
        class_name(cid, class_names): areas for cid, areas in instance_by_class.items()
    }
    return result


def summarize(results: List[dict], class_names: Dict[int, str]) -> dict:
    readable = [r for r in results if r["img_readable"] and r["mask_readable"]]

    # 1. 总图片数量
    total_images = len(results)

    # 2. 图片尺寸
    size_counter = Counter(r["image_size"] for r in readable if r["image_size"])

    # 3. 各类别图片数量（含该类别像素的图片数）
    images_per_class = Counter()
    for r in readable:
        for cid in r["classes_present"]:
            images_per_class[cid] += 1

    # 4. 各类别像素数量
    pixels_per_class = Counter()
    for r in readable:
        for cid, cnt in r["pixel_counts"].items():
            pixels_per_class[cid] += cnt

    # 5. 缺陷面积分布
    all_areas = [a for r in readable for a in r["instance_areas"]]
    area_stats = _numeric_stats(all_areas)

    # 6. 缺陷占整张图片比例
    ratios = [r["defect_pixel_ratio"] for r in readable]
    ratio_stats = _numeric_stats(ratios)

    # 7. 每张图片缺陷实例数量
    instance_counts = [r["instance_count"] for r in readable]
    instance_stats = _numeric_stats(instance_counts)
    instance_hist = Counter(instance_counts)

    # 8. 空 mask
    empty_masks = [r["stem"] for r in readable if r["empty_mask"]]

    # 尺寸不一致 / 读取失败
    size_mismatch = [r["stem"] for r in readable if not r["size_match"]]
    unreadable = [
        r["stem"]
        for r in results
        if not r["img_readable"] or not r["mask_readable"]
    ]

    return {
        "total_images": total_images,
        "readable_pairs": len(readable),
        "image_sizes": {
            f"{w}x{h}": cnt for (w, h), cnt in sorted(size_counter.items())
        },
        "images_per_class": {
            f"{cid}:{class_name(cid, class_names)}": images_per_class[cid]
            for cid in sorted(images_per_class)
        },
        "pixels_per_class": {
            f"{cid}:{class_name(cid, class_names)}": int(pixels_per_class[cid])
            for cid in sorted(pixels_per_class)
        },
        "defect_area_distribution": area_stats,
        "defect_area_histogram_bins": _histogram_bins(all_areas, bins=20),
        "defect_ratio_distribution": ratio_stats,
        "instances_per_image": {
            **instance_stats,
            "histogram": {str(k): v for k, v in sorted(instance_hist.items())},
        },
        "empty_masks": {
            "count": len(empty_masks),
            "examples": empty_masks[:50],
        },
        "size_mismatch": {
            "count": len(size_mismatch),
            "examples": size_mismatch[:50],
        },
        "unreadable": {
            "count": len(unreadable),
            "examples": unreadable[:50],
        },
        "_raw": {
            "all_areas": all_areas,
            "ratios": ratios,
            "instance_counts": instance_counts,
        },
    }


def _numeric_stats(values: Sequence[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "p25": None,
            "p75": None,
            "p95": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def _histogram_bins(values: Sequence[float], bins: int = 20) -> List[dict]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    hist, edges = np.histogram(arr, bins=bins)
    return [
        {
            "bin_start": float(edges[i]),
            "bin_end": float(edges[i + 1]),
            "count": int(hist[i]),
        }
        for i in range(len(hist))
    ]


def check_correspondence(
    images: Dict[str, Path],
    masks: Dict[str, Path],
) -> dict:
    img_stems = set(images)
    mask_stems = set(masks)
    only_image = sorted(img_stems - mask_stems)
    only_mask = sorted(mask_stems - img_stems)
    paired = sorted(img_stems & mask_stems)
    return {
        "image_count": len(images),
        "mask_count": len(masks),
        "paired_count": len(paired),
        "one_to_one": len(only_image) == 0 and len(only_mask) == 0 and len(images) == len(masks),
        "only_in_images": only_image[:100],
        "only_in_images_count": len(only_image),
        "only_in_masks": only_mask[:100],
        "only_in_masks_count": len(only_mask),
        "paired_stems": paired,
    }


def analyze_dirs(
    img_dir: Path,
    mask_dir: Path,
    class_names: Dict[int, str],
    desc: str = "analyzing",
) -> Tuple[dict, List[dict]]:
    images = list_files(img_dir, IMAGE_EXTS)
    masks = list_files(mask_dir, MASK_EXTS)
    correspondence = check_correspondence(images, masks)

    results: List[dict] = []
    for stem in tqdm(correspondence["paired_stems"], desc=desc):
        results.append(analyze_pair(images[stem], masks[stem], class_names))

    # 仅有一侧的文件也记入未读/缺失
    for stem in check_correspondence(images, masks)["only_in_images"]:
        results.append(
            {
                "stem": stem,
                "img_path": str(images[stem]),
                "mask_path": None,
                "img_readable": True,
                "mask_readable": False,
                "size_match": False,
                "empty_mask": False,
                "image_size": None,
                "mask_shape": None,
                "classes_present": [],
                "pixel_counts": {},
                "defect_pixel_ratio": 0.0,
                "instance_count": 0,
                "instance_areas": [],
                "instance_by_class": {},
            }
        )
    for stem in check_correspondence(images, masks)["only_in_masks"]:
        results.append(
            {
                "stem": stem,
                "img_path": None,
                "mask_path": str(masks[stem]),
                "img_readable": False,
                "mask_readable": True,
                "size_match": False,
                "empty_mask": False,
                "image_size": None,
                "mask_shape": None,
                "classes_present": [],
                "pixel_counts": {},
                "defect_pixel_ratio": 0.0,
                "instance_count": 0,
                "instance_areas": [],
                "instance_by_class": {},
            }
        )

    summary = summarize(results, class_names)
    summary["correspondence"] = {
        k: v for k, v in correspondence.items() if k != "paired_stems"
    }
    return summary, results


def save_plots(summary: dict, output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[警告] 未安装 matplotlib，跳过绘图。可执行: pip install matplotlib")
        return

    raw = summary.get("_raw", {})
    output_dir.mkdir(parents=True, exist_ok=True)

    # 缺陷面积分布
    areas = raw.get("all_areas", [])
    if areas:
        plt.figure(figsize=(8, 4.5))
        plt.hist(areas, bins=40, color="#4C78A8", edgecolor="white")
        plt.xlabel("Defect instance area (pixels)")
        plt.ylabel("Count")
        plt.title("Defect Area Distribution")
        plt.tight_layout()
        plt.savefig(output_dir / "defect_area_distribution.png", dpi=150)
        plt.close()

        plt.figure(figsize=(8, 4.5))
        plt.hist(np.log10(np.asarray(areas) + 1), bins=40, color="#F58518", edgecolor="white")
        plt.xlabel("log10(area + 1)")
        plt.ylabel("Count")
        plt.title("Defect Area Distribution (log10)")
        plt.tight_layout()
        plt.savefig(output_dir / "defect_area_distribution_log.png", dpi=150)
        plt.close()

    # 缺陷占比
    ratios = raw.get("ratios", [])
    if ratios:
        plt.figure(figsize=(8, 4.5))
        plt.hist(ratios, bins=40, color="#54A24B", edgecolor="white")
        plt.xlabel("Defect pixel ratio")
        plt.ylabel("Count")
        plt.title("Defect / Image Ratio Distribution")
        plt.tight_layout()
        plt.savefig(output_dir / "defect_ratio_distribution.png", dpi=150)
        plt.close()

    # 每图实例数
    counts = raw.get("instance_counts", [])
    if counts:
        plt.figure(figsize=(8, 4.5))
        max_c = int(max(counts))
        bins = np.arange(0, max_c + 2) - 0.5
        plt.hist(counts, bins=bins, color="#E45756", edgecolor="white")
        plt.xlabel("Instances per image")
        plt.ylabel("Count")
        plt.title("Instances per Image")
        plt.tight_layout()
        plt.savefig(output_dir / "instances_per_image.png", dpi=150)
        plt.close()

    # 类别图片数 / 像素数柱状图
    def bar_plot(data: dict, title: str, ylabel: str, filename: str) -> None:
        if not data:
            return
        labels = list(data.keys())
        values = list(data.values())
        plt.figure(figsize=(8, 4.5))
        plt.bar(labels, values, color="#72B7B2")
        plt.xticks(rotation=20, ha="right")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=150)
        plt.close()

    bar_plot(
        summary.get("images_per_class", {}),
        "Images per Class",
        "Image count",
        "images_per_class.png",
    )
    # 像素图去掉 background 以免量级淹没缺陷类
    pix = {
        k: v
        for k, v in summary.get("pixels_per_class", {}).items()
        if not k.startswith("0:")
    }
    bar_plot(pix, "Pixels per Class (excl. background)", "Pixel count", "pixels_per_class.png")
    print(f"图表已保存至: {output_dir}")


def print_report(title: str, summary: dict) -> None:
    corr = summary.get("correspondence", {})
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    print("\n[1] 总图片数量")
    print(f"  图片文件数: {corr.get('image_count', summary['total_images'])}")
    print(f"  Mask 文件数: {corr.get('mask_count', 'N/A')}")
    print(f"  成对可分析数: {summary['readable_pairs']}")

    print("\n[2] 图片尺寸")
    for size, cnt in summary["image_sizes"].items():
        print(f"  {size}: {cnt}")
    if summary["size_mismatch"]["count"]:
        print(f"  尺寸不一致对数: {summary['size_mismatch']['count']}")
        print(f"  示例: {summary['size_mismatch']['examples'][:10]}")

    print("\n[3] 各类别图片数量（含该类别的图片）")
    for name, cnt in summary["images_per_class"].items():
        print(f"  {name}: {cnt}")

    print("\n[4] 各类别像素数量")
    total_pix = sum(summary["pixels_per_class"].values()) or 1
    for name, cnt in summary["pixels_per_class"].items():
        print(f"  {name}: {cnt} ({cnt / total_pix * 100:.2f}%)")

    print("\n[5] 缺陷面积分布（连通域实例，像素）")
    for k, v in summary["defect_area_distribution"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

    print("\n[6] 缺陷占整张图片比例")
    for k, v in summary["defect_ratio_distribution"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.6f}")
        else:
            print(f"  {k}: {v}")

    print("\n[7] 每张图片缺陷实例数量")
    inst = summary["instances_per_image"]
    for k, v in inst.items():
        if k == "histogram":
            continue
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")
    hist_items = list(inst.get("histogram", {}).items())[:20]
    if hist_items:
        print("  histogram (前20档):")
        for k, v in hist_items:
            print(f"    {k} 个实例: {v} 张图")

    print("\n[8] 是否存在空 mask")
    print(f"  空 mask 数量: {summary['empty_masks']['count']}")
    if summary["empty_masks"]["examples"]:
        print(f"  示例: {summary['empty_masks']['examples'][:10]}")

    print("\n[9] image 与 mask 是否一一对应")
    print(f"  一一对应: {corr.get('one_to_one', False)}")
    print(f"  仅有 image 无 mask: {corr.get('only_in_images_count', 0)}")
    print(f"  仅有 mask 无 image: {corr.get('only_in_masks_count', 0)}")
    if corr.get("only_in_images"):
        print(f"  仅有 image 示例: {corr['only_in_images'][:10]}")
    if corr.get("only_in_masks"):
        print(f"  仅有 mask 示例: {corr['only_in_masks'][:10]}")

    if summary["unreadable"]["count"]:
        print(f"\n[额外] 无法读取: {summary['unreadable']['count']}")
        print(f"  示例: {summary['unreadable']['examples'][:10]}")


def dump_json(summary: dict, path: Path) -> None:
    serializable = {k: v for k, v in summary.items() if k != "_raw"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"JSON 报告已保存: {path}")


def resolve_class_names(args: argparse.Namespace) -> Dict[int, str]:
    names = dict(DEFAULT_CLASS_NAMES)
    if args.class_names:
        custom = json.loads(args.class_names)
        names.update({int(k): str(v) for k, v in custom.items()})
    return names


def main() -> None:
    args = parse_args()
    class_names = resolve_class_names(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: Dict[str, dict] = {}

    if args.split_root:
        split_root = Path(args.split_root)
        for split in ("train", "val", "test"):
            img_dir = split_root / "img_dir" / split
            mask_dir = split_root / "ann_dir" / split
            if not img_dir.exists() or not mask_dir.exists():
                print(f"[跳过] 未找到划分: {split}")
                continue
            summary, _ = analyze_dirs(
                img_dir, mask_dir, class_names, desc=f"{split}"
            )
            print_report(f"Split = {split}", summary)
            dump_json(summary, output_dir / f"report_{split}.json")
            if args.save_plots:
                save_plots(summary, output_dir / f"plots_{split}")
            all_summaries[split] = {k: v for k, v in summary.items() if k != "_raw"}
    else:
        img_dir = Path(args.img_dir) if args.img_dir else Path(args.data_root) / "imgs"
        mask_dir = Path(args.mask_dir) if args.mask_dir else Path(args.data_root) / "masks"
        if not img_dir.exists():
            raise FileNotFoundError(f"图片目录不存在: {img_dir}")
        if not mask_dir.exists():
            raise FileNotFoundError(f"Mask 目录不存在: {mask_dir}")

        summary, _ = analyze_dirs(img_dir, mask_dir, class_names, desc="full")
        print_report(f"Data = {img_dir.parent}", summary)
        dump_json(summary, output_dir / "report_full.json")
        if args.save_plots:
            save_plots(summary, output_dir / "plots_full")
        all_summaries["full"] = {k: v for k, v in summary.items() if k != "_raw"}

    dump_json(all_summaries, output_dir / "report_all.json")
    print("\n分析完成。")


if __name__ == "__main__":
    main()
