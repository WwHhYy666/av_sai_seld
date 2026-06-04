from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def _top_points(component: np.ndarray, energy: np.ndarray, k: int) -> list[list[float]]:
    ys, xs = np.where(component)
    if ys.size == 0:
        y, x = np.unravel_index(np.argmax(energy), energy.shape)
        return [[float(x), float(y), float(np.clip(energy[y, x], 0, 1))]]
    vals = energy[ys, xs]
    order = np.argsort(-vals)[:k]
    return [[float(xs[i]), float(ys[i]), float(np.clip(vals[i], 0, 1))] for i in order]


def _boundary_points(component: np.ndarray, energy: np.ndarray, k: int) -> list[list[float]]:
    if k <= 0 or not component.any():
        return []
    eroded = ndimage.binary_erosion(component)
    boundary = component & ~eroded
    ys, xs = np.where(boundary)
    if ys.size == 0:
        return []
    if ys.size > k:
        idx = np.linspace(0, ys.size - 1, k).round().astype(np.int64)
        ys, xs = ys[idx], xs[idx]
    return [[float(x), float(y), float(np.clip(energy[y, x], 0, 1))] for y, x in zip(ys, xs)]


def _interior_points(component: np.ndarray, energy: np.ndarray, k: int) -> list[list[float]]:
    if k <= 0 or not component.any():
        return []
    ys, xs = np.where(component)
    vals = energy[ys, xs]
    if ys.size > k:
        idx = np.argpartition(vals, -k)[-k:]
        ys, xs, vals = ys[idx], xs[idx], vals[idx]
        order = np.argsort(-vals)
        ys, xs, vals = ys[order], xs[order], vals[order]
    return [[float(x), float(y), float(np.clip(v, 0, 1))] for y, x, v in zip(ys, xs, vals)]


def _dedupe_points(points: list[list[float]], max_points: int) -> list[list[float]]:
    seen: set[tuple[int, int]] = set()
    out: list[list[float]] = []
    for x, y, v in points:
        key = (int(round(x)), int(round(y)))
        if key in seen:
            continue
        seen.add(key)
        out.append([float(np.clip(x, 0, 359)), float(np.clip(y, 0, 179)), float(np.clip(v, 0, 1))])
        if len(out) >= max_points:
            break
    return out


def _split_component_by_peaks(
    component: np.ndarray,
    score_map: np.ndarray,
    peak_map: np.ndarray,
    peak_thr: float,
    max_instances: int,
) -> list[np.ndarray]:
    """Split one connected energy island with local maxima when several peaks exist."""
    if max_instances <= 1 or int(component.sum()) <= 1:
        return [component]
    local_max = score_map == ndimage.maximum_filter(score_map, size=5, mode="nearest")
    peak_mask = component & local_max & (peak_map >= peak_thr)
    peak_ys, peak_xs = np.where(peak_mask)
    if peak_ys.size <= 1:
        return [component]
    peak_scores = score_map[peak_ys, peak_xs]
    order = np.argsort(-peak_scores)[:max_instances]
    seeds = np.stack([peak_ys[order], peak_xs[order]], axis=1).astype(np.float32)
    ys, xs = np.where(component)
    pts = np.stack([ys, xs], axis=1).astype(np.float32)
    dy = pts[:, None, 0] - seeds[None, :, 0]
    dx = np.abs(pts[:, None, 1] - seeds[None, :, 1])
    dx = np.minimum(dx, float(component.shape[1]) - dx)
    d2 = dy * dy + dx * dx
    assign = np.argmin(d2, axis=1)
    parts: list[np.ndarray] = []
    min_pixels = max(1, int(component.sum()) // max(8, max_instances * 12))
    for seed_idx in range(seeds.shape[0]):
        sub = np.zeros_like(component, dtype=bool)
        chosen = assign == seed_idx
        if int(chosen.sum()) < min_pixels:
            continue
        sub[ys[chosen], xs[chosen]] = True
        parts.append(sub)
    return parts or [component]


def _gaussian_blob_points(peak_y: int, peak_x: int, peak_energy: float, image_h: int, image_w: int, sigma_deg: float, radius_deg: float, max_points: int) -> list[list[float]]:
    # Around the equator 1 pixel is approximately 1 degree horizontally and vertically
    # for the 360x180 task canvas. This is enough for export sampling.
    radius = max(2, int(round(radius_deg)))
    points: list[list[float]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            dist2 = float(dx * dx + dy * dy)
            if dist2 > radius * radius:
                continue
            y = int(np.clip(peak_y + dy, 0, image_h - 1))
            x = int((peak_x + dx) % image_w)
            val = float(peak_energy * np.exp(-0.5 * dist2 / max(1e-6, sigma_deg * sigma_deg)))
            if val > 0.02:
                points.append([float(x), float(y), float(np.clip(val, 0, 1))])
    points.sort(key=lambda p: -p[2])
    return _dedupe_points(points, max_points)


def _select_peaks(score_map: np.ndarray, threshold: float, max_instances: int, min_separation: int = 10) -> list[tuple[int, int, float]]:
    if max_instances <= 0:
        return []
    flat = score_map.reshape(-1)
    if flat.size == 0:
        return []
    k = min(flat.size, max(max_instances * 12, max_instances))
    if k < flat.size:
        idx = np.argpartition(flat, -k)[-k:]
        idx = idx[np.argsort(-flat[idx])]
    else:
        idx = np.argsort(-flat)
    peaks: list[tuple[int, int, float]] = []
    sep2 = float(min_separation * min_separation)
    for flat_idx in idx:
        score = float(flat[flat_idx])
        if score < threshold:
            break
        y, x = np.unravel_index(int(flat_idx), score_map.shape)
        if any(
            (
                float(y - py) ** 2
                + min(float(abs(x - px)), float(score_map.shape[1] - abs(x - px))) ** 2
            )
            < sep2
            for py, px, _ in peaks
        ):
            continue
        peaks.append((int(y), int(x), score))
        if len(peaks) >= max_instances:
            break
    return peaks


def _local_region_points(
    peak_y: int,
    peak_x: int,
    energy: np.ndarray,
    score_map: np.ndarray,
    threshold: float,
    cfg: dict[str, Any],
) -> list[list[float]]:
    pp = cfg.get("postprocess", {})
    max_points = int(pp.get("max_region_points", 120))
    boundary_k = int(pp.get("boundary_points", 48))
    interior_k = int(pp.get("interior_points", 48))
    top_k = int(pp.get("top_k_points", 20))
    radius = max(3, int(round(float(pp.get("fast_region_radius_deg", pp.get("gaussian_blob_radius_deg", 14.0))))))
    image_h, image_w = energy.shape
    y0 = max(0, peak_y - radius)
    y1 = min(image_h, peak_y + radius + 1)
    x0 = max(0, peak_x - radius)
    x1 = min(image_w, peak_x + radius + 1)
    local_score = score_map[y0:y1, x0:x1]
    local_energy = energy[y0:y1, x0:x1]
    if local_score.size == 0:
        return [[float(peak_x), float(peak_y), float(np.clip(energy[peak_y, peak_x], 0, 1))]]
    mask = local_score >= threshold
    if not mask.any():
        mask = np.zeros_like(local_score, dtype=bool)
        mask[peak_y - y0, peak_x - x0] = True

    points = [[float(peak_x), float(peak_y), float(np.clip(energy[peak_y, peak_x], 0, 1))]]

    if boundary_k > 0:
        inner = np.zeros_like(mask, dtype=bool)
        if mask.shape[0] > 2 and mask.shape[1] > 2:
            inner[1:-1, 1:-1] = (
                mask[1:-1, 1:-1]
                & mask[:-2, 1:-1]
                & mask[2:, 1:-1]
                & mask[1:-1, :-2]
                & mask[1:-1, 2:]
            )
        boundary = mask & ~inner
        ys, xs = np.where(boundary)
        if ys.size > boundary_k:
            pick = np.linspace(0, ys.size - 1, boundary_k).round().astype(np.int64)
            ys, xs = ys[pick], xs[pick]
        points.extend(
            [float(x0 + x), float(y0 + y), float(np.clip(local_energy[y, x], 0, 1))]
            for y, x in zip(ys, xs)
        )

    if interior_k > 0:
        ys, xs = np.where(mask)
        vals = local_energy[ys, xs] if ys.size else np.asarray([], dtype=np.float32)
        if ys.size > interior_k:
            pick = np.argpartition(vals, -interior_k)[-interior_k:]
            ys, xs, vals = ys[pick], xs[pick], vals[pick]
            order = np.argsort(-vals)
            ys, xs, vals = ys[order], xs[order], vals[order]
        points.extend(
            [float(x0 + x), float(y0 + y), float(np.clip(v, 0, 1))]
            for y, x, v in zip(ys, xs, vals)
        )

    if len(points) < min(max_points, top_k):
        for x, y, v in _top_points(mask, local_energy, min(max_points, top_k) - len(points)):
            points.append([float(x0 + x), float(y0 + y), float(v)])
    return _dedupe_points(points, max_points)


def component_to_segmentation(
    component: np.ndarray,
    energy: np.ndarray,
    export_mode: str,
    cfg: dict[str, Any],
) -> list[list[float]]:
    pp = cfg.get("postprocess", {})
    top_k = int(pp.get("top_k_points", 20))
    max_points = int(pp.get("max_region_points", 120))
    boundary_k = int(pp.get("boundary_points", 48))
    interior_k = int(pp.get("interior_points", 48))
    if export_mode == "topk_points_only":
        return _top_points(component, energy, top_k)
    peak_y, peak_x = np.unravel_index(np.argmax(np.where(component, energy, -1.0)), energy.shape)
    peak = [[float(peak_x), float(peak_y), float(np.clip(energy[peak_y, peak_x], 0, 1))]]
    if export_mode == "gaussian_blob_region":
        return _gaussian_blob_points(
            int(peak_y),
            int(peak_x),
            float(max(energy[peak_y, peak_x], 0.25)),
            energy.shape[0],
            energy.shape[1],
            sigma_deg=float(pp.get("gaussian_blob_sigma_deg", 6.0)),
            radius_deg=float(pp.get("gaussian_blob_radius_deg", 14.0)),
            max_points=max_points,
        )
    if export_mode == "convex_hull_region":
        # A dependency-light approximation: export component boundary plus high-energy interior.
        points = peak + _boundary_points(component, energy, max_points - 1)
        points += _interior_points(component, energy, max(0, max_points - len(points)))
        return _dedupe_points(points, max_points)
    # Default contour_region_points: peak + boundary samples + high-energy interior.
    points = peak
    points += _boundary_points(component, energy, boundary_k)
    points += _interior_points(component, energy, interior_k)
    if len(points) < min(max_points, top_k):
        points += _top_points(component, energy, min(max_points, top_k) - len(points))
    return _dedupe_points(points, max_points)


def outputs_to_annotations(
    outputs: dict[str, torch.Tensor],
    start_frame: int = 0,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    cfg = cfg or {}
    pp = cfg.get("postprocess", {})
    num_classes = int(cfg.get("num_classes", 13))
    image_h = int(cfg.get("data", {}).get("image_height", 180))
    image_w = int(cfg.get("data", {}).get("image_width", 360))
    top_k = int(pp.get("top_k_points", 20))
    export_mode = str(pp.get("export_mode", "contour_region_points"))
    act_thr = float(pp.get("activity_threshold", 0.35))
    energy_thr = float(pp.get("energy_threshold", 0.25))
    peak_thr = float(pp.get("peak_threshold", 0.25))
    min_pixels = int(pp.get("min_component_pixels", 1))
    max_instances = int(pp.get("max_instances_per_class", 3))
    max_classes_per_frame = int(pp.get("max_classes_per_frame", num_classes))
    min_instance_score = float(pp.get("min_instance_score", 0.0))
    relative_thr = float(pp.get("relative_threshold", 0.45))
    distance_scale = float(cfg.get("model", {}).get("distance_scale_cm", 500.0))
    temporal_smoothing = float(pp.get("temporal_smoothing", 0.0))
    use_connected_components = bool(pp.get("use_connected_components", False))
    peak_min_separation = int(pp.get("peak_min_separation", 10))

    activity = torch.sigmoid(outputs["activity_logits"]).detach()
    energy = torch.sigmoid(outputs["energy_logits"]).detach()
    peak = torch.sigmoid(outputs["peak_logits"]).detach()
    distance = F.softplus(outputs["distance_raw"]).detach() * distance_scale
    if energy.ndim == 5:
        energy = energy[0]
        peak = peak[0]
        distance = distance[0]
        activity = activity[0]
    # Keep interpolation on the model device. Moving low-resolution maps to CPU
    # first makes full-split inference spend most of its time in CPU upsampling.
    energy_up = F.interpolate(energy.flatten(0, 1).unsqueeze(1), size=(image_h, image_w), mode="bilinear", align_corners=False)
    peak_up = F.interpolate(peak.flatten(0, 1).unsqueeze(1), size=(image_h, image_w), mode="bilinear", align_corners=False)
    dist_up = F.interpolate(distance.flatten(0, 1).unsqueeze(1), size=(image_h, image_w), mode="bilinear", align_corners=False)
    t = energy.shape[0]
    energy_np = energy_up.squeeze(1).reshape(t, num_classes, image_h, image_w).cpu().numpy()
    peak_np = peak_up.squeeze(1).reshape(t, num_classes, image_h, image_w).cpu().numpy()
    dist_np = dist_up.squeeze(1).reshape(t, num_classes, image_h, image_w).cpu().numpy()
    act_np = activity.cpu().numpy()
    if temporal_smoothing > 0 and t > 1:
        alpha = float(np.clip(temporal_smoothing, 0.0, 0.8))
        for ti in range(1, t):
            energy_np[ti] = (1.0 - alpha) * energy_np[ti] + alpha * energy_np[ti - 1]

    annotations: list[dict[str, Any]] = []
    energy_max = energy_np.reshape(t, num_classes, -1).max(axis=-1)
    peak_max = peak_np.reshape(t, num_classes, -1).max(axis=-1)
    score_bound = 0.65 * energy_max + 0.35 * peak_max
    class_gate = (act_np >= act_thr) | (score_bound >= max(energy_thr, peak_thr))
    for ti in range(t):
        class_candidates: list[tuple[float, int]] = []
        for c in np.where(class_gate[ti])[0].tolist():
            max_score = float(score_bound[ti, c])
            act_score = float(act_np[ti, c])
            class_candidates.append((0.5 * act_score + 0.5 * max_score, c))
        class_candidates.sort(reverse=True)
        if max_classes_per_frame > 0:
            class_candidates = class_candidates[:max_classes_per_frame]
        for _, c in class_candidates:
            act_score = float(act_np[ti, c])
            emap = energy_np[ti, c]
            pmap = peak_np[ti, c]
            score_map = 0.65 * emap + 0.35 * pmap
            max_score = float(score_map.max())
            if act_score < act_thr and max_score < max(energy_thr, peak_thr):
                continue
            adaptive_thr = max(energy_thr, float(score_map.max()) * relative_thr)
            if not use_connected_components:
                peaks = _select_peaks(
                    score_map,
                    threshold=min(max(energy_thr, peak_thr), adaptive_thr),
                    max_instances=max_instances,
                    min_separation=peak_min_separation,
                )
                if not peaks:
                    y, x = np.unravel_index(np.argmax(score_map), score_map.shape)
                    peaks = [(int(y), int(x), float(score_map[y, x]))]
                for peak_y, peak_x, comp_score in peaks[:max_instances]:
                    if export_mode == "gaussian_blob_region":
                        points = _gaussian_blob_points(
                            int(peak_y),
                            int(peak_x),
                            float(max(emap[peak_y, peak_x], 0.25)),
                            emap.shape[0],
                            emap.shape[1],
                            sigma_deg=float(pp.get("gaussian_blob_sigma_deg", 6.0)),
                            radius_deg=float(pp.get("gaussian_blob_radius_deg", 14.0)),
                            max_points=int(pp.get("max_region_points", 120)),
                        )
                    elif export_mode == "topk_points_only":
                        points = _top_points(score_map >= adaptive_thr, emap, top_k)
                    else:
                        points = _local_region_points(int(peak_y), int(peak_x), emap, score_map, adaptive_thr, cfg)
                    if not points:
                        continue
                    ys = [int(round(p[1])) for p in points]
                    xs = [int(round(p[0])) for p in points]
                    dist_val = float(np.mean(dist_np[ti, c, ys, xs])) if xs else 0.0
                    score = float(np.clip(0.5 * act_score + 0.3 * max(p[2] for p in points) + 0.2 * comp_score, 0.0, 1.0))
                    if score < min_instance_score:
                        continue
                    annotations.append(
                        {
                            "metadata_frame_index": int(start_frame + ti),
                            "category_id": int(c),
                            "score": score,
                            "distance": max(0.0, dist_val),
                            "segmentation": [points],
                        }
                    )
                continue
            mask = (score_map >= adaptive_thr) | (pmap >= peak_thr)
            labels, n_comp = ndimage.label(mask)
            comps: list[tuple[float, np.ndarray]] = []
            for comp_id in range(1, n_comp + 1):
                comp = labels == comp_id
                if int(comp.sum()) < min_pixels:
                    continue
                for sub_comp in _split_component_by_peaks(comp, score_map, pmap, peak_thr, max_instances):
                    if int(sub_comp.sum()) >= min_pixels:
                        comps.append((float(score_map[sub_comp].max()), sub_comp))
            if not comps:
                y, x = np.unravel_index(np.argmax(score_map), score_map.shape)
                comps = [(float(score_map[y, x]), np.zeros_like(mask, dtype=bool))]
                comps[0][1][y, x] = True
            comps.sort(key=lambda x: x[0], reverse=True)
            for comp_score, comp in comps[:max_instances]:
                points = component_to_segmentation(comp, emap, export_mode, cfg)
                if not points:
                    continue
                ys = [int(round(p[1])) for p in points]
                xs = [int(round(p[0])) for p in points]
                dist_val = float(np.mean(dist_np[ti, c, ys, xs])) if xs else 0.0
                score = float(np.clip(0.5 * act_score + 0.3 * max(p[2] for p in points) + 0.2 * comp_score, 0.0, 1.0))
                if score < min_instance_score:
                    continue
                annotations.append(
                    {
                        "metadata_frame_index": int(start_frame + ti),
                        "category_id": int(c),
                        "score": score,
                        "distance": max(0.0, dist_val),
                        "segmentation": [points],
                    }
                )
    return annotations


def write_json(path: Path, annotations: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump({"annotations": annotations}, f, indent=2)
