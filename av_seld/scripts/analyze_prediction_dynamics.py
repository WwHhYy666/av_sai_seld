from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_annotations(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    anns = data.get("annotations", [])
    if not isinstance(anns, list):
        raise ValueError(f"{path} does not contain an annotations list")
    return [ann for ann in anns if isinstance(ann, dict)]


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


def weighted_centroid(points: list[tuple[float, float, float]], width: int = 360) -> tuple[float, float, float, float, float]:
    if not points:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0.0
    weights = np.asarray([max(0.0, p[2]) for p in points], dtype=np.float64)
    if float(weights.sum()) <= 0:
        weights = np.ones(len(points), dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    linear_x = float(np.average(xs, weights=weights))
    linear_y = float(np.average(ys, weights=weights))
    angles = xs / float(width) * 2.0 * np.pi
    sin_mean = float(np.average(np.sin(angles), weights=weights))
    cos_mean = float(np.average(np.cos(angles), weights=weights))
    circ = (np.arctan2(sin_mean, cos_mean) % (2.0 * np.pi)) / (2.0 * np.pi) * float(width)
    concentration = float(np.hypot(sin_mean, cos_mean))
    return linear_x, linear_y, float(circ), linear_y, concentration


def sparse_energy_map(events: list[dict[str, Any]], height: int = 180, width: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    for ann in events:
        for x_f, y_f, v_f in iter_points(ann):
            x = int(round(x_f)) % width
            y = int(np.clip(round(y_f), 0, height - 1))
            canvas[y, x] = max(canvas[y, x], float(np.clip(v_f, 0.0, 1.0)))
    return canvas


def save_plot(path: Path, x: list[int], series: list[tuple[str, list[float]]], ylabel: str) -> None:
    plt.figure(figsize=(10, 4))
    for label, values in series:
        plt.plot(x, values, label=label, linewidth=1.4)
    plt.xlabel("metadata_frame_index")
    plt.ylabel(ylabel)
    if len(series) > 1:
        plt.legend(loc="best")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze temporal dynamics in an AV-SELD prediction JSON.")
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    pred_json = Path(args.pred_json).expanduser().resolve()
    sequence = pred_json.stem
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else Path("outputs/demo_static_blob_debug") / sequence
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = load_annotations(pred_json)
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        try:
            by_frame[int(ann["metadata_frame_index"])].append(ann)
        except (KeyError, TypeError, ValueError):
            continue
    for events in by_frame.values():
        events.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)

    frames = sorted(by_frame)
    rows: list[dict[str, Any]] = []
    maps: list[np.ndarray] = []
    for frame in frames:
        events = by_frame[frame]
        scores = [float(e.get("score", 0.0)) for e in events]
        cats = Counter(int(e.get("category_id", -1)) for e in events)
        all_points: list[tuple[float, float, float]] = []
        top_points: list[tuple[float, float, float]] = []
        top = events[0] if events else {}
        for event in events:
            all_points.extend(iter_points(event))
        top_points = iter_points(top) if top else []
        cx, cy, ccx, ccy, circular_concentration = weighted_centroid(all_points)
        top_cx, top_cy, top_ccx, top_ccy, _ = weighted_centroid(top_points)
        emap = sparse_energy_map(events)
        maps.append(emap)
        if emap.size and float(emap.max()) > 0:
            arg_y, arg_x = np.unravel_index(int(np.argmax(emap)), emap.shape)
            arg_v = float(emap[arg_y, arg_x])
        else:
            arg_x = arg_y = -1
            arg_v = 0.0
        nonzero = int(np.count_nonzero(emap > 0))
        rows.append(
            {
                "frame": frame,
                "num_annotations": len(events),
                "category_counts": dict(cats),
                "top_category": int(top.get("category_id", -1)) if top else -1,
                "score_mean": mean(scores) if scores else 0.0,
                "score_std": pstdev(scores) if len(scores) > 1 else 0.0,
                "score_max": max(scores) if scores else 0.0,
                "centroid_x": cx,
                "centroid_y": cy,
                "circular_centroid_x": ccx,
                "circular_centroid_y": ccy,
                "circular_concentration": circular_concentration,
                "top_centroid_x": top_cx,
                "top_centroid_y": top_cy,
                "top_circular_centroid_x": top_ccx,
                "top_circular_centroid_y": top_ccy,
                "argmax_x": int(arg_x),
                "argmax_y": int(arg_y),
                "argmax_value": arg_v,
                "nonzero_area": nonzero,
            }
        )

    l1 = [0.0]
    l2 = [0.0]
    changed_pixels = [0]
    for prev, curr in zip(maps, maps[1:]):
        diff = curr - prev
        l1.append(float(np.abs(diff).mean()))
        l2.append(float(np.sqrt(np.square(diff).mean())))
        changed_pixels.append(int(np.count_nonzero(np.abs(diff) > 1e-6)))
    for row, a, b, c in zip(rows, l1, l2, changed_pixels):
        row["map_l1_from_prev"] = a
        row["map_l2_from_prev"] = b
        row["changed_pixels_from_prev"] = c

    csv_path = out_dir / "prediction_dynamics_frame_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["frame"])
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "prediction_dynamics_stats.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")

    if rows:
        x = [int(r["frame"]) for r in rows]
        save_plot(
            out_dir / "centroid_trajectory.png",
            x,
            [
                ("centroid_x", [float(r["centroid_x"]) for r in rows]),
                ("centroid_y", [float(r["centroid_y"]) for r in rows]),
                ("argmax_x", [float(r["argmax_x"]) for r in rows]),
                ("argmax_y", [float(r["argmax_y"]) for r in rows]),
            ],
            "pixel",
        )
        save_plot(out_dir / "score_over_time.png", x, [("score_max", [float(r["score_max"]) for r in rows]), ("score_mean", [float(r["score_mean"]) for r in rows])], "score")
        save_plot(out_dir / "event_count_over_time.png", x, [("annotations", [float(r["num_annotations"]) for r in rows])], "count")
        save_plot(
            out_dir / "map_diff_over_time.png",
            x,
            [
                ("L1 mean", [float(r["map_l1_from_prev"]) for r in rows]),
                ("L2 rms", [float(r["map_l2_from_prev"]) for r in rows]),
            ],
            "difference",
        )

    all_cats = Counter(int(a.get("category_id", -1)) for a in annotations)
    scores_all = [float(a.get("score", 0.0)) for a in annotations]
    frame_gaps = [b - a for a, b in zip(frames, frames[1:])]
    near_boundary_centroid = sum(
        1 for r in rows if float(r["centroid_x"]) <= 20.0 or float(r["centroid_x"]) >= 340.0 or float(r["argmax_x"]) <= 20.0 or float(r["argmax_x"]) >= 340.0
    )
    argmax_unique = len({(int(r["argmax_x"]), int(r["argmax_y"])) for r in rows})
    centroid_x_vals = np.asarray([float(r["centroid_x"]) for r in rows], dtype=np.float64) if rows else np.asarray([])
    centroid_y_vals = np.asarray([float(r["centroid_y"]) for r in rows], dtype=np.float64) if rows else np.asarray([])
    score_std_all = pstdev(scores_all) if len(scores_all) > 1 else 0.0
    static_centroid = bool(
        rows
        and np.nanstd(centroid_x_vals) < 2.0
        and np.nanstd(centroid_y_vals) < 2.0
        and argmax_unique <= max(3, int(len(rows) * 0.03))
    )
    constant_scores = bool(score_std_all < 0.002)
    single_category = len([c for c in all_cats if c >= 0]) <= 1
    contiguous = bool(frames and set(frame_gaps) <= {1})

    report = [
        "# Prediction Dynamics Report",
        "",
        f"Prediction JSON: `{pred_json}`",
        f"Frames with predictions: {len(frames)}",
        f"Annotation count: {len(annotations)}",
        f"Frame range: {frames[0] if frames else 'n/a'} to {frames[-1] if frames else 'n/a'}",
        f"metadata_frame_index contiguous: {contiguous}",
        f"Category distribution: `{dict(all_cats)}`",
        f"Score mean/std/min/max: {mean(scores_all) if scores_all else 0.0:.6f} / {score_std_all:.6f} / {min(scores_all) if scores_all else 0.0:.6f} / {max(scores_all) if scores_all else 0.0:.6f}",
        f"Centroid x mean/std/range: {float(np.nanmean(centroid_x_vals)) if rows else 0.0:.3f} / {float(np.nanstd(centroid_x_vals)) if rows else 0.0:.3f} / {float(np.nanmin(centroid_x_vals)) if rows else 0.0:.3f}-{float(np.nanmax(centroid_x_vals)) if rows else 0.0:.3f}",
        f"Centroid y mean/std/range: {float(np.nanmean(centroid_y_vals)) if rows else 0.0:.3f} / {float(np.nanstd(centroid_y_vals)) if rows else 0.0:.3f} / {float(np.nanmin(centroid_y_vals)) if rows else 0.0:.3f}-{float(np.nanmax(centroid_y_vals)) if rows else 0.0:.3f}",
        f"Unique sparse energy argmax positions: {argmax_unique}",
        f"Frames near x boundary by centroid/argmax: {near_boundary_centroid}/{len(rows)}",
        f"Nonzero sparse area mean/std: {mean([int(r['nonzero_area']) for r in rows]) if rows else 0.0:.3f} / {pstdev([int(r['nonzero_area']) for r in rows]) if len(rows) > 1 else 0.0:.3f}",
        f"Frame-to-frame map L1 mean/max: {mean(l1[1:]) if len(l1) > 1 else 0.0:.8f} / {max(l1[1:]) if len(l1) > 1 else 0.0:.8f}",
        f"Frame-to-frame map L2 mean/max: {mean(l2[1:]) if len(l2) > 1 else 0.0:.8f} / {max(l2[1:]) if len(l2) > 1 else 0.0:.8f}",
        "",
        "## Diagnosis Flags",
        "",
        f"- single_category: {single_category}",
        f"- constant_scores_std_lt_0.002: {constant_scores}",
        f"- spatially_static_centroid_and_argmax: {static_centroid}",
        f"- boundary_locked: {near_boundary_centroid == len(rows) and bool(rows)}",
        "",
        "## Artifacts",
        "",
        f"- Frame stats CSV: `{csv_path}`",
        f"- Raw stats JSON: `{out_dir / 'prediction_dynamics_stats.json'}`",
        f"- Plots: `centroid_trajectory.png`, `score_over_time.png`, `event_count_over_time.png`, `map_diff_over_time.png`",
        "",
    ]
    (out_dir / "prediction_dynamics_report.md").write_text("\n".join(report), encoding="utf-8")
    print(out_dir / "prediction_dynamics_report.md")


if __name__ == "__main__":
    main()
