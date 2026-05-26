from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from av_seld.data.dataset import SequenceRecord, discover_sequences
from av_seld.utils.config import load_config


def load_annotations(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return [ann for ann in data.get("annotations", []) if isinstance(ann, dict)]


def find_sequence_record(cfg: dict[str, Any], sequence: str) -> SequenceRecord:
    cfg_probe = dict(cfg)
    cfg_probe.setdefault("data", {})["scan_label_max_frame"] = False
    records: list[SequenceRecord] = []
    for split in ("test", "train"):
        try:
            records.extend(discover_sequences(cfg_probe, split))
        except FileNotFoundError:
            continue
    matches = [record for record in records if record.sequence == sequence]
    if not matches:
        raise FileNotFoundError(f"Could not discover sequence {sequence!r}")
    return matches[0]


def by_frame(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        try:
            out[int(ann["metadata_frame_index"])].append(ann)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def iter_points(ann: dict[str, Any]) -> list[tuple[float, float, float]]:
    points: list[tuple[float, float, float]] = []
    for poly in ann.get("segmentation", []) or []:
        if not isinstance(poly, list):
            continue
        for pt in poly:
            if isinstance(pt, list) and len(pt) >= 3:
                try:
                    points.append((float(pt[0]), float(pt[1]), float(pt[2])))
                except (TypeError, ValueError):
                    continue
    return points


def energy_map(events: list[dict[str, Any]], height: int = 180, width: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    for ann in events:
        for x_f, y_f, v_f in iter_points(ann):
            x = int(round(x_f)) % width
            y = int(np.clip(round(y_f), 0, height - 1))
            canvas[y, x] = max(canvas[y, x], float(np.clip(v_f, 0.0, 1.0)))
    if canvas.max() > 0:
        canvas = ndimage.gaussian_filter(canvas, sigma=3.0, mode=("nearest", "wrap"))
        canvas = canvas / max(float(canvas.max()), 1e-6)
    return canvas


def centroid(events: list[dict[str, Any]]) -> tuple[float, float]:
    points = []
    for ann in events:
        points.extend(iter_points(ann))
    if not points:
        return float("nan"), float("nan")
    weights = np.asarray([max(0.0, p[2]) for p in points], dtype=np.float64)
    if float(weights.sum()) <= 0:
        weights = np.ones(len(points), dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    return float(np.average(xs, weights=weights)), float(np.average(ys, weights=weights))


def colorize(arr: np.ndarray) -> Image.Image:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - float(arr.min())
    if float(arr.max()) > 0:
        arr = arr / float(arr.max())
    rgb = (plt.get_cmap("inferno")(arr)[..., :3] * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def overlay(gt: np.ndarray, pred: np.ndarray) -> Image.Image:
    rgb = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.float32)
    rgb[..., 1] = np.clip(gt, 0, 1) * 255.0
    rgb[..., 0] = np.clip(pred, 0, 1) * 255.0
    rgb[..., 2] = np.clip(np.minimum(gt, pred), 0, 1) * 255.0
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def save_plot(path: Path, frames: list[int], gt_x: list[float], pred_x: list[float], gt_y: list[float], pred_y: list[float]) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(frames, gt_x, label="GT x", linewidth=1.4)
    plt.plot(frames, pred_x, label="Pred x", linewidth=1.4)
    plt.plot(frames, gt_y, label="GT y", linewidth=1.4)
    plt.plot(frames, pred_y, label="Pred y", linewidth=1.4)
    plt.xlabel("metadata_frame_index")
    plt.ylabel("pixel")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GT label rendering against prediction maps for diagnostics.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--start_frame", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(Path(args.config).expanduser().resolve())
    record = find_sequence_record(cfg, args.sequence)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_by_frame = by_frame(load_annotations(record.label_path))
    pred_by_frame = by_frame(load_annotations(Path(args.pred_json).expanduser().resolve()))

    rows = []
    frames = list(range(int(args.start_frame), int(args.start_frame) + int(args.num_frames)))
    for frame in frames:
        gt_events = gt_by_frame.get(frame, [])
        pred_events = pred_by_frame.get(frame, [])
        gt_map = energy_map(gt_events)
        pred_map = energy_map(pred_events)
        gt_cx, gt_cy = centroid(gt_events)
        pred_cx, pred_cy = centroid(pred_events)
        rows.append(
            {
                "frame": frame,
                "gt_events": len(gt_events),
                "pred_events": len(pred_events),
                "gt_categories": dict(Counter(int(a.get("category_id", -1)) for a in gt_events)),
                "pred_categories": dict(Counter(int(a.get("category_id", -1)) for a in pred_events)),
                "gt_centroid_x": gt_cx,
                "gt_centroid_y": gt_cy,
                "pred_centroid_x": pred_cx,
                "pred_centroid_y": pred_cy,
                "gt_nonzero_area": int(np.count_nonzero(gt_map > 0.05)),
                "pred_nonzero_area": int(np.count_nonzero(pred_map > 0.05)),
                "map_l1": float(np.abs(gt_map - pred_map).mean()),
            }
        )
        if frame in {frames[0], frames[min(25, len(frames) - 1)], frames[min(50, len(frames) - 1)], frames[min(75, len(frames) - 1)], frames[-1]}:
            colorize(gt_map).save(out_dir / f"gt_frame_{frame:06d}.png")
            colorize(pred_map).save(out_dir / f"pred_frame_{frame:06d}.png")
            overlay(gt_map, pred_map).save(out_dir / f"overlay_frame_{frame:06d}.png")
            colorize(np.abs(gt_map - pred_map)).save(out_dir / f"difference_frame_{frame:06d}.png")

    gt_x = [float(r["gt_centroid_x"]) for r in rows if not np.isnan(float(r["gt_centroid_x"]))]
    gt_y = [float(r["gt_centroid_y"]) for r in rows if not np.isnan(float(r["gt_centroid_y"]))]
    pred_x = [float(r["pred_centroid_x"]) for r in rows if not np.isnan(float(r["pred_centroid_x"]))]
    pred_y = [float(r["pred_centroid_y"]) for r in rows if not np.isnan(float(r["pred_centroid_y"]))]
    save_plot(
        out_dir / "gt_pred_centroid_trajectory.png",
        [int(r["frame"]) for r in rows],
        [float(r["gt_centroid_x"]) for r in rows],
        [float(r["pred_centroid_x"]) for r in rows],
        [float(r["gt_centroid_y"]) for r in rows],
        [float(r["pred_centroid_y"]) for r in rows],
    )

    gt_boundary = sum(1 for r in rows if not np.isnan(float(r["gt_centroid_x"])) and (float(r["gt_centroid_x"]) <= 20 or float(r["gt_centroid_x"]) >= 340))
    pred_boundary = sum(1 for r in rows if not np.isnan(float(r["pred_centroid_x"])) and (float(r["pred_centroid_x"]) <= 20 or float(r["pred_centroid_x"]) >= 340))
    lines = [
        "# GT Vs Prediction Report",
        "",
        f"Sequence: `{record.split_dir}/{record.sequence}`",
        f"GT label: `{record.label_path}`",
        f"Prediction JSON: `{Path(args.pred_json).expanduser().resolve()}`",
        f"Frames compared: {frames[0]} to {frames[-1]}",
        "",
        "## Summary",
        "",
        f"- GT event count mean/std: {mean([int(r['gt_events']) for r in rows]):.3f} / {pstdev([int(r['gt_events']) for r in rows]) if len(rows) > 1 else 0.0:.3f}",
        f"- Pred event count mean/std: {mean([int(r['pred_events']) for r in rows]):.3f} / {pstdev([int(r['pred_events']) for r in rows]) if len(rows) > 1 else 0.0:.3f}",
        f"- GT centroid x mean/std/range: {mean(gt_x) if gt_x else 0.0:.3f} / {pstdev(gt_x) if len(gt_x) > 1 else 0.0:.3f} / {min(gt_x) if gt_x else 0.0:.3f}-{max(gt_x) if gt_x else 0.0:.3f}",
        f"- Pred centroid x mean/std/range: {mean(pred_x) if pred_x else 0.0:.3f} / {pstdev(pred_x) if len(pred_x) > 1 else 0.0:.3f} / {min(pred_x) if pred_x else 0.0:.3f}-{max(pred_x) if pred_x else 0.0:.3f}",
        f"- GT centroid y mean/std/range: {mean(gt_y) if gt_y else 0.0:.3f} / {pstdev(gt_y) if len(gt_y) > 1 else 0.0:.3f} / {min(gt_y) if gt_y else 0.0:.3f}-{max(gt_y) if gt_y else 0.0:.3f}",
        f"- Pred centroid y mean/std/range: {mean(pred_y) if pred_y else 0.0:.3f} / {pstdev(pred_y) if len(pred_y) > 1 else 0.0:.3f} / {min(pred_y) if pred_y else 0.0:.3f}-{max(pred_y) if pred_y else 0.0:.3f}",
        f"- GT boundary centroid frames: {gt_boundary}/{len(rows)}",
        f"- Pred boundary centroid frames: {pred_boundary}/{len(rows)}",
        f"- Mean GT-vs-pred map L1: {mean([float(r['map_l1']) for r in rows]):.8f}",
        "",
        "## Diagnosis Flags",
        "",
        f"- gt_is_boundary_locked: {gt_boundary == len(rows)}",
        f"- gt_is_dynamic_by_centroid_std: {pstdev(gt_x) > 2.0 if len(gt_x) > 1 else False}",
        f"- prediction_is_boundary_locked: {pred_boundary == len(rows)}",
        f"- prediction_is_static_by_centroid_std: {pstdev(pred_x) < 2.0 and pstdev(pred_y) < 2.0 if len(pred_x) > 1 and len(pred_y) > 1 else False}",
        "",
        "## Artifacts",
        "",
        "- `gt_pred_centroid_trajectory.png`",
        "- `gt_frame_*.png`, `pred_frame_*.png`, `overlay_frame_*.png`, `difference_frame_*.png`",
        "",
    ]
    report = out_dir / "gt_vs_pred_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "gt_vs_pred_stats.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
