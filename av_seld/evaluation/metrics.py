from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from av_seld.evaluation.render import render_annotations_by_class
from av_seld.utils.geometry import angular_distance_deg


def _limited_points(poly: list, max_points: int = 96):
    if len(poly) <= max_points:
        return poly
    stride = max(1, len(poly) // max_points)
    return poly[::stride][:max_points]


def load_json_annotations(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f).get("annotations", [])


def frame_class_f1(gt: list[dict], pred: list[dict]) -> dict[str, float]:
    gt_set = {(int(a["metadata_frame_index"]), int(a["category_id"])) for a in gt}
    pr_set = {(int(a["metadata_frame_index"]), int(a["category_id"])) for a in pred}
    tp = len(gt_set & pr_set)
    fp = len(pr_set - gt_set)
    fn = len(gt_set - pr_set)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _peak_xy(ann: dict) -> tuple[float, float] | None:
    best = None
    best_v = -1.0
    for poly in ann.get("segmentation", []) or []:
        for pt in _limited_points(poly, max_points=128):
            if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                v = float(pt[2])
                if v > best_v:
                    best_v = v
                    best = (float(pt[0]), float(pt[1]))
    return best


def localization_error(gt: list[dict], pred: list[dict]) -> dict[str, float]:
    gt_by_key: dict[tuple[int, int], list[dict]] = {}
    pr_by_key: dict[tuple[int, int], list[dict]] = {}
    for ann in gt:
        gt_by_key.setdefault((int(ann["metadata_frame_index"]), int(ann["category_id"])), []).append(ann)
    for ann in pred:
        pr_by_key.setdefault((int(ann["metadata_frame_index"]), int(ann["category_id"])), []).append(ann)
    errors: list[float] = []
    for key in sorted(set(gt_by_key) & set(pr_by_key)):
        gxy = [_peak_xy(a) for a in gt_by_key[key]]
        pxy = [_peak_xy(a) for a in pr_by_key[key]]
        gxy = [p for p in gxy if p is not None]
        pxy = [p for p in pxy if p is not None]
        if not gxy or not pxy:
            continue
        cost = np.zeros((len(gxy), len(pxy)), dtype=np.float32)
        for i, g in enumerate(gxy):
            for j, p in enumerate(pxy):
                cost[i, j] = angular_distance_deg(g[0], g[1], p[0], p[1])
        rows, cols = linear_sum_assignment(cost)
        errors.extend(float(cost[i, j]) for i, j in zip(rows, cols))
    return {
        "localization_error_deg": float(np.mean(errors)) if errors else 0.0,
        "localization_matches": len(errors),
    }


def map_metrics(
    gt: list[dict],
    pred: list[dict],
    sigma_deg: float = 6.0,
    energy_threshold: float = 0.1,
    render_height: int = 45,
    render_width: int = 90,
) -> dict[str, float]:
    gt_maps = render_annotations_by_class(gt, height=render_height, width=render_width, sigma_deg=sigma_deg)
    pr_maps = render_annotations_by_class(pred, height=render_height, width=render_width, sigma_deg=sigma_deg)
    keys = sorted(set(gt_maps) | set(pr_maps))
    if not keys:
        return {"mse": 0.0, "mae": 0.0, "pearson_r": 0.0, "ap50": 0.0}
    mses, maes, cors, ious = [], [], [], []
    for key in keys:
        g = gt_maps.get(key)
        p = pr_maps.get(key)
        if g is None:
            g = np.zeros_like(p)
        if p is None:
            p = np.zeros_like(g)
        diff = p - g
        mses.append(float(np.mean(diff * diff)))
        maes.append(float(np.mean(np.abs(diff))))
        gv, pv = g.reshape(-1), p.reshape(-1)
        if np.std(gv) > 1e-8 and np.std(pv) > 1e-8:
            cors.append(float(np.corrcoef(gv, pv)[0, 1]))
        gb = g >= energy_threshold
        pb = p >= energy_threshold
        union = np.logical_or(gb, pb).sum()
        inter = np.logical_and(gb, pb).sum()
        if union > 0:
            ious.append(float(inter / union))
    return {
        "mse": float(np.mean(mses)),
        "mae": float(np.mean(maes)),
        "pearson_r": float(np.mean(cors)) if cors else 0.0,
        "ap50": float(np.mean([iou >= 0.5 for iou in ious])) if ious else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def distance_rde(gt: list[dict], pred: list[dict]) -> dict[str, float]:
    gt_by_key: dict[tuple[int, int], list[dict]] = {}
    for ann in gt:
        if "distance" in ann:
            gt_by_key.setdefault((int(ann["metadata_frame_index"]), int(ann["category_id"])), []).append(ann)
    errors = []
    for ann in pred:
        if "distance" not in ann:
            continue
        key = (int(ann["metadata_frame_index"]), int(ann["category_id"]))
        cands = gt_by_key.get(key, [])
        if not cands:
            continue
        gd = float(cands[0].get("distance", 0.0))
        if gd > 1e-6:
            errors.append(abs(float(ann["distance"]) - gd) / gd)
    return {"distance_rde": float(np.mean(errors)) if errors else 0.0, "distance_matches": len(errors)}
