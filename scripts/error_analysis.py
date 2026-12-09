#!/usr/bin/env python3
"""Analyze a validation prediction dump written by scripts/evaluate.py.

Prints a report covering per-class counts, IoU 0.50 matches, missed-box
geometry, and the AP50 change after removing each false-positive bucket.
Use --out to save the report as JSON.

Run from the project root:  python scripts/error_analysis.py --preds PATH
"""
from __future__ import annotations

import argparse
import json
import sys
import pathlib
import math
from collections import Counter, defaultdict
from statistics import median

import torch
from torchvision.ops import box_iou

# --- make `src` importable from the project root ------------------------------
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data.voc import CLASS_TO_ID, VALID_CLASSES  # noqa: E402
from evaluation.detect_eval import compute_map  # noqa: E402

MATCH_IOU = 0.5
BACKGROUND_IOU = 0.1
FP_BUCKETS = ("duplicate", "class confusion", "localisation", "background", "other")


# --- matching and false positives ---------------------------------------------
def fp_bucket(overlaps: list[float], same_class: set[int], matched: list[bool]) -> str:
    if any(overlaps[i] >= MATCH_IOU and matched[i] for i in same_class):
        return "duplicate"
    if any(iou >= MATCH_IOU for i, iou in enumerate(overlaps) if i not in same_class):
        return "class confusion"
    if any(BACKGROUND_IOU <= overlaps[i] < MATCH_IOU for i in same_class):
        return "localisation"
    if max(overlaps, default=0) < BACKGROUND_IOU:
        return "background"
    return "other"


def match_image(pred: dict, target: dict) -> tuple[list[int], dict[int, str], list[int]]:
    """Return TP indices, FP buckets keyed by detection index, and missed GT indices."""
    scores = pred["scores"].tolist()
    pred_labels = pred["labels"].tolist()
    gt_labels = target["labels"].tolist()
    overlaps = box_iou(pred["boxes"], target["boxes"]).tolist()
    gt_by_class = defaultdict(set)
    for index, label in enumerate(gt_labels):
        gt_by_class[label].add(index)

    matched = [False] * len(gt_labels)
    tp, fp = [], {}
    for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        ious = overlaps[index]
        same_class = gt_by_class.get(pred_labels[index], set())
        candidates = (i for i in sorted(same_class) if not matched[i])
        best = max(candidates, key=ious.__getitem__, default=None)
        if best is not None and ious[best] >= MATCH_IOU:
            matched[best] = True
            tp.append(index)
        else:
            fp[index] = fp_bucket(ious, same_class, matched)

    fn = [i for i, is_matched in enumerate(matched) if not is_matched]
    return tp, fp, fn


# --- missed-box geometry (xyxy, no +1) ----------------------------------------
def box_geometry(box: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid ground-truth box: {box}")
    return math.sqrt(width * height), max(width, height) / min(width, height)


def geometry_summary(rows: list[tuple[float, float]]) -> dict | None:
    if not rows:
        return None
    sizes, aspects = zip(*rows)
    return {"median_size_px": median(sizes), "median_aspect": median(aspects)}


def ap50_without_bucket(preds: list[dict], targets: list[dict],
                        image_buckets: list[dict[int, str]], bucket: str) -> float:
    filtered = []
    for pred, fp in zip(preds, image_buckets):
        keep = torch.tensor(
            [fp.get(i) != bucket for i in range(len(pred["labels"]))],
            dtype=torch.bool,
        )
        filtered.append({key: pred[key][keep] for key in ("boxes", "scores", "labels")})
    return float(compute_map(filtered, targets, class_metrics=True)["map_50"])


# --- analysis passes ----------------------------------------------------------
def analyze_counts(preds: list[dict], targets: list[dict]) -> dict:
    if len(preds) != len(targets):
        raise ValueError("Prediction and target lists must have one entry per image.")

    gt_counts = Counter(label for target in targets for label in target["labels"].tolist())
    pred_counts = Counter(label for pred in preds for label in pred["labels"].tolist())
    class_ids = [CLASS_TO_ID[name] for name in VALID_CLASSES]
    label_names = {label: name for name, label in CLASS_TO_ID.items()}
    extra_ids = sorted((gt_counts.keys() | pred_counts.keys()) - set(class_ids))
    class_ids.extend(extra_ids)
    for label in extra_ids:
        label_names.setdefault(label, f"unmapped:{label}")

    return {
        "images": len(targets),
        "empty_gt_images": sum(len(target["boxes"]) == 0 for target in targets),
        "total_gt": sum(gt_counts.values()),
        "total_predictions": sum(pred_counts.values()),
        "per_class": {
            label_names[label]: {
                "label_id": label,
                "gt": gt_counts[label],
                "predictions": pred_counts[label],
            }
            for label in class_ids
        },
    }


def analyze_errors(preds: list[dict], targets: list[dict], per_class: dict) -> dict:
    tp_counts, fp_counts, fn_counts, bucket_counts = Counter(), Counter(), Counter(), Counter()
    gt_geometry, fn_geometry = defaultdict(list), defaultdict(list)
    image_buckets = []
    missed_boxes = []
    for image_index, (pred, target) in enumerate(zip(preds, targets)):
        tp, fp, fn = match_image(pred, target)
        labels = pred["labels"].tolist()
        tp_counts.update(labels[i] for i in tp)
        fp_counts.update(labels[i] for i in fp)
        bucket_counts.update(fp.values())
        image_buckets.append(fp)

        gt_labels = target["labels"].tolist()
        geometry = [box_geometry(box) for box in target["boxes"].tolist()]
        for label, measurement in zip(gt_labels, geometry):
            gt_geometry[label].append(measurement)
        for index in fn:
            label = gt_labels[index]
            fn_counts[label] += 1
            fn_geometry[label].append(geometry[index])
            size, aspect = geometry[index]
            missed_boxes.append({
                "image_index": image_index,
                "gt_index": index,
                "label_id": label,
                "size_px": size,
                "aspect": aspect,
            })

    classes = {}
    for name, row in per_class.items():
        label = row["label_id"]
        classes[name] = {
            "tp": tp_counts[label],
            "fp": fp_counts[label],
            "fn": fn_counts[label],
            "gt_geometry": geometry_summary(gt_geometry[label]),
            "fn_geometry": geometry_summary(fn_geometry[label]),
        }

    baseline = float(compute_map(preds, targets, class_metrics=True)["map_50"])
    buckets = {}
    for bucket in FP_BUCKETS:
        count = bucket_counts[bucket]
        ap50 = ap50_without_bucket(preds, targets, image_buckets, bucket) if count else baseline
        buckets[bucket] = {"count": count, "ap50_without": ap50, "delta_ap50": ap50 - baseline}

    return {
        "match_iou": MATCH_IOU,
        "background_iou": BACKGROUND_IOU,
        "per_class": classes,
        "missed_boxes": missed_boxes,
        "baseline_ap50": baseline,
        "fp_buckets": buckets,
    }


# --- reporting ----------------------------------------------------------------
def _format_geometry(summary: dict | None) -> str:
    if summary is None:
        return "-"
    return f"{summary['median_size_px']:.1f} px / {summary['median_aspect']:.1f}"


def _print_report(report: dict) -> None:
    counts = report["counts"]
    print("=" * 60)
    print("VALIDATION — DETECTION ERROR ANALYSIS")
    print("=" * 60)
    print(f"images                : {counts['images']}")
    print(f"images with no GT     : {counts['empty_gt_images']}")
    print(f"{'Class':<16} {'GT':>6} {'Preds':>6}")
    for name, row in counts["per_class"].items():
        print(f"{name:<16} {row['gt']:>6} {row['predictions']:>6}")
    print(f"{'Total':<16} {counts['total_gt']:>6} {counts['total_predictions']:>6}")

    errors = report.get("errors")
    if errors is None:
        return

    print("-" * 60)
    print(f"{'Class':<16} {'TP':>6} {'FP':>6} {'FN':>6}")
    for name, row in errors["per_class"].items():
        print(f"{name:<16} {row['tp']:>6} {row['fp']:>6} {row['fn']:>6}")
    print("\nMedian size (sqrt area) / aspect ratio (long side / short side)")
    print(f"{'Class':<16} {'All GT':>20} {'Missed GT':>20}")
    for name, row in errors["per_class"].items():
        print(f"{name:<16} {_format_geometry(row['gt_geometry']):>20} "
              f"{_format_geometry(row['fn_geometry']):>20}")

    print(f"\nBaseline AP50: {errors['baseline_ap50']:.4f}")
    print(f"{'FP bucket':<16} {'Count':>6} {'AP50 without':>14} {'Delta AP50':>12}")
    for bucket, row in errors["fp_buckets"].items():
        print(f"{bucket:<16} {row['count']:>6} {row['ap50_without']:>14.4f} "
              f"{row['delta_ap50']:>+12.4f}")


# --- driver -------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, type=pathlib.Path, help="saved prediction dump")
    ap.add_argument("--counts-only", action="store_true", help="skip matching and AP50 comparisons")
    ap.add_argument("--out", type=pathlib.Path, help="optional JSON report path")
    args = ap.parse_args(argv)

    if args.out is not None and args.out.resolve() == args.preds.resolve():
        ap.error("--out must be different from --preds")

    dump = torch.load(args.preds, map_location="cpu", weights_only=True)
    preds, targets = dump["preds"], dump["targets"]
    counts = analyze_counts(preds, targets)
    report = {"predictions_file": str(args.preds), "counts": counts}
    if not args.counts_only:
        report["errors"] = analyze_errors(preds, targets, counts["per_class"])

    _print_report(report)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nsaved JSON -> {args.out}")


if __name__ == "__main__":
    main()
