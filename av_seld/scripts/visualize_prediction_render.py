from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from av_seld.evaluation.metrics import load_json_annotations, map_metrics
from av_seld.evaluation.render import render_annotations_by_class
from av_seld.utils.config import load_config


def _sum_maps(annotations: list[dict], sigma_deg: float) -> np.ndarray:
    maps = render_annotations_by_class(annotations, sigma_deg=sigma_deg)
    if not maps:
        return np.zeros((180, 360), dtype=np.float32)
    canvas = np.zeros((180, 360), dtype=np.float32)
    for value in maps.values():
        canvas = np.maximum(canvas, value)
    return np.clip(canvas, 0.0, 1.0)


def _save_gray(path: Path, arr: np.ndarray) -> None:
    arr = np.nan_to_num(arr)
    arr = arr - arr.min()
    if arr.max() > 0:
        arr = arr / arr.max()
    img = (arr * 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


def _save_overlay(path: Path, gt: np.ndarray, pred: np.ndarray) -> None:
    rgb = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    rgb[..., 1] = (np.clip(gt, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def _topk_only(annotations: list[dict], k: int) -> list[dict]:
    out = []
    for ann in annotations:
        copy = dict(ann)
        pts = []
        for poly in ann.get("segmentation", []) or []:
            pts.extend(poly)
        pts = sorted(pts, key=lambda p: float(p[2]), reverse=True)[:k]
        copy["segmentation"] = [pts] if pts else []
        out.append(copy)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--gt_json", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_frames", type=int, default=12)
    parser.add_argument("--max_pred_annotations", type=int, default=1200)
    args = parser.parse_args()
    cfg = load_config(args.config)
    sigma = float(cfg.get("eval", {}).get("sigma_deg", 6.0))
    top_k = int(cfg.get("postprocess", {}).get("top_k_points", 20))
    pred = load_json_annotations(Path(args.pred_json))
    gt = load_json_annotations(Path(args.gt_json))
    gt_frames = sorted({int(a["metadata_frame_index"]) for a in gt})[: args.max_frames]
    frame_set = set(gt_frames)
    gt = [a for a in gt if int(a.get("metadata_frame_index", -1)) in frame_set]
    pred = [a for a in pred if int(a.get("metadata_frame_index", -1)) in frame_set]
    if len(pred) > args.max_pred_annotations:
        pred = sorted(pred, key=lambda a: float(a.get("score", 0.0)), reverse=True)[: args.max_pred_annotations]
    pred_topk = _topk_only(pred, top_k)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    gt_map = _sum_maps(gt, sigma)
    pred_map = _sum_maps(pred, sigma)
    topk_map = _sum_maps(pred_topk, sigma)
    _save_gray(out / "gt_rendered_energy.png", gt_map)
    _save_gray(out / "pred_rendered_energy.png", pred_map)
    _save_gray(out / "pred_topk_only_rendered_energy.png", topk_map)
    _save_overlay(out / "overlay_gt_green_pred_red.png", gt_map, pred_map)
    _save_gray(out / "absolute_difference.png", np.abs(pred_map - gt_map))

    metrics = {
        "region_aware": map_metrics(gt, pred, sigma_deg=sigma),
        "topk_only_from_same_predictions": map_metrics(gt, pred_topk, sigma_deg=sigma),
        "num_pred_annotations": len(pred),
        "num_gt_annotations": len(gt),
    }
    (out / "render_debug_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
