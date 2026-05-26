from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from av_seld.data.labels import sequence_name_from_label
from av_seld.data.dataset import load_exclusion_list, scan_sequence_inventory, write_missing_video_exclusion_files
from av_seld.evaluation.metrics import distance_rde, frame_class_f1, load_json_annotations, localization_error, map_metrics
from av_seld.evaluation.validate_json import validate_dir
from av_seld.utils.config import apply_loss_profile, apply_overrides, load_config


def find_gt(labels_root: Path, sequence: str) -> Path | None:
    for path in labels_root.rglob(f"{sequence}_std.json"):
        return path
    for path in labels_root.rglob(f"{sequence}.json"):
        return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_root", default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--loss_profile", default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.loss_profile:
        cfg = apply_loss_profile(cfg, args.loss_profile)
    cfg = apply_overrides(cfg, args.set)
    pred_dir = Path(args.pred_dir)
    gt_root = Path(args.gt_root or cfg["labels_root"])
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    excluded = load_exclusion_list(cfg)
    validation = validate_dir(pred_dir)
    if not validation["valid"]:
        raise SystemExit("Prediction JSON validation failed")
    per_file = {}
    all_gt, all_pred = [], []
    pred_files = [
        p
        for p in sorted(pred_dir.glob("*.json"))
        if not p.name.startswith("eval_summary") and not p.name.endswith("_metrics.json")
    ]
    for pred_path in pred_files:
        sequence = pred_path.stem
        gt_path = find_gt(gt_root, sequence)
        if gt_path is None:
            continue
        key = f"{gt_path.parent.name}/{sequence}"
        if bool(cfg.get("data", {}).get("require_video", False)) and key in excluded:
            continue
        gt = load_json_annotations(gt_path)
        pred = load_json_annotations(pred_path)
        f1 = frame_class_f1(gt, pred)
        maps = map_metrics(gt, pred, sigma_deg=float(cfg.get("eval", {}).get("sigma_deg", 6.0)), energy_threshold=float(cfg.get("eval", {}).get("energy_threshold", 0.1)))
        dist = distance_rde(gt, pred)
        loc = localization_error(gt, pred)
        per_file[pred_path.name] = {**f1, **maps, **loc, **dist, "gt": str(gt_path)}
        all_gt.extend(gt)
        all_pred.extend(pred)
    map_keys = ["mse", "mae", "pearson_r", "ap50", "mean_iou"]
    map_overall = {
        key: float(np.mean([float(item[key]) for item in per_file.values() if key in item])) if per_file else 0.0
        for key in map_keys
    }
    summary = {
        "pred_dir": str(pred_dir),
        "num_files": len(per_file),
        "json_valid": validation["valid"],
        "overall": {
            **frame_class_f1(all_gt, all_pred),
            **map_overall,
            **localization_error(all_gt, all_pred),
            **distance_rde(all_gt, all_pred),
        },
        "files": per_file,
        "note": "AP50 is an approximate rendered-mask IoU proxy, not pycocotools COCO mAP. Overall map metrics are averaged over per-file rendered metrics to keep full-split evaluation bounded.",
    }
    summary_paths = [pred_dir / "eval_summary.json"]
    if pred_dir.name == "pred_json":
        summary_paths.append(pred_dir.parent / "eval_summary.json")
    for path in summary_paths:
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = ["# Evaluation Summary", "", f"Prediction dir: `{pred_dir}`", "", "## Overall"]
    for k, v in summary["overall"].items():
        md.append(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}")
    md.append("")
    md.append(summary["note"])
    md_text = "\n".join(md) + "\n"
    md_paths = [pred_dir / "eval_summary.md"]
    if pred_dir.name == "pred_json":
        md_paths.append(pred_dir.parent / "eval_summary.md")
    for path in md_paths:
        path.write_text(md_text, encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
