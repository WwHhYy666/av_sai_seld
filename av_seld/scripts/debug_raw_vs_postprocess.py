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
import torch
import torch.nn.functional as F
from PIL import Image

from av_seld.data.audio_features import extract_features_for_segment, load_audio_cache_segment
from av_seld.data.dataset import SequenceRecord, discover_sequences
from av_seld.data.video_features import load_visual_cache_segment
from av_seld.models import build_model
from av_seld.models.postprocess import outputs_to_annotations
from av_seld.utils.config import load_config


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


def centroid(points: list[tuple[float, float, float]]) -> tuple[float, float]:
    if not points:
        return float("nan"), float("nan")
    w = np.asarray([max(0.0, p[2]) for p in points], dtype=np.float64)
    if float(w.sum()) <= 0.0:
        w = np.ones(len(points), dtype=np.float64)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    ys = np.asarray([p[1] for p in points], dtype=np.float64)
    return float(np.average(xs, weights=w)), float(np.average(ys, weights=w))


def postprocess_map(events: list[dict[str, Any]], height: int = 180, width: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    for ann in events:
        for x_f, y_f, v_f in iter_points(ann):
            x = int(round(x_f)) % width
            y = int(np.clip(round(y_f), 0, height - 1))
            canvas[y, x] = max(canvas[y, x], float(np.clip(v_f, 0.0, 1.0)))
    return canvas


def colorize_map(arr: np.ndarray) -> Image.Image:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - float(arr.min())
    max_v = float(arr.max())
    if max_v > 0:
        arr = arr / max_v
    rgb = (plt.get_cmap("inferno")(arr)[..., :3] * 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def annotations_by_frame(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        try:
            by[int(ann["metadata_frame_index"])].append(ann)
        except (KeyError, TypeError, ValueError):
            continue
    for events in by.values():
        events.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return by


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


def load_model_checked(cfg: dict[str, Any], checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    model = build_model(cfg).to(device).eval()
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("model", ckpt)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}")
    return model, ckpt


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


def load_inputs(cfg: dict[str, Any], record: Any, start: int, n: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    data_cfg = cfg.get("data", {})
    audio = None
    if bool(data_cfg.get("use_audio_cache", cfg.get("audio", {}).get("use_cache", False))):
        audio_root = Path(data_cfg.get("audio_cache_root", cfg.get("audio_cache_root", ""))).expanduser()
        audio = load_audio_cache_segment(audio_root, record.split_dir, record.sequence, start, n)
    if audio is None:
        audio = extract_features_for_segment(record.audio_path, start, n, cfg)
    visual_pack = load_visual_cache_segment(
        record.visual_cache_path,
        start,
        n,
        expected_channels=int(cfg.get("visual", {}).get("heatmap_channels", 24)),
        visual_cfg=cfg.get("visual", {}),
    )
    return audio, visual_pack


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare raw model maps and postprocess output for one sequence.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=100)
    parser.add_argument("--start_frame", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(Path(args.config).expanduser().resolve())
    cfg = dict(cfg)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_checked(cfg, Path(args.checkpoint).expanduser().resolve(), device)
    record = find_sequence_record(cfg, args.sequence)

    image_h = int(cfg.get("data", {}).get("image_height", 180))
    image_w = int(cfg.get("data", {}).get("image_width", 360))
    chunk = int(cfg.get("data", {}).get("chunk_frames", 96))
    num_classes = int(cfg.get("num_classes", 13))
    total = int(args.num_frames)
    start0 = int(args.start_frame)

    annotations: list[dict[str, Any]] = []
    energy_low_parts: list[np.ndarray] = []
    peak_low_parts: list[np.ndarray] = []
    activity_parts: list[np.ndarray] = []
    selected_raw_energy: list[np.ndarray] = []
    selected_raw_peak: list[np.ndarray] = []
    selected_score_map: list[np.ndarray] = []

    with torch.no_grad():
        offset = 0
        while offset < total:
            start = start0 + offset
            n = min(chunk, total - offset)
            audio, visual_pack = load_inputs(cfg, record, start, n)
            outputs = model(
                audio.unsqueeze(0).to(device),
                visual_pack["visual"].unsqueeze(0).to(device),
                visual_pack["visual_mask"].unsqueeze(0).to(device),
                visual_pack["visual_tokens"].unsqueeze(0).to(device),
                visual_pack["visual_token_mask"].unsqueeze(0).to(device),
                visual_pack["heatmap_embedding"].unsqueeze(0).to(device),
            )
            annotations.extend(outputs_to_annotations(outputs, start_frame=start, cfg=cfg))
            energy = torch.sigmoid(outputs["energy_logits"])[0].detach()
            peak = torch.sigmoid(outputs["peak_logits"])[0].detach()
            activity = torch.sigmoid(outputs["activity_logits"])[0].detach()
            energy_low_parts.append(energy.cpu().to(torch.float16).numpy())
            peak_low_parts.append(peak.cpu().to(torch.float16).numpy())
            activity_parts.append(activity.cpu().to(torch.float16).numpy())
            energy_up = F.interpolate(energy.flatten(0, 1).unsqueeze(1), size=(image_h, image_w), mode="bilinear", align_corners=False)
            peak_up = F.interpolate(peak.flatten(0, 1).unsqueeze(1), size=(image_h, image_w), mode="bilinear", align_corners=False)
            energy_up = energy_up.squeeze(1).reshape(n, num_classes, image_h, image_w)
            peak_up = peak_up.squeeze(1).reshape(n, num_classes, image_h, image_w)
            score_up = 0.65 * energy_up + 0.35 * peak_up
            top_class = score_up.flatten(2).amax(dim=-1).argmax(dim=-1)
            for ti in range(n):
                cls = int(top_class[ti].item())
                selected_raw_energy.append(energy_up[ti, cls].cpu().to(torch.float16).numpy())
                selected_raw_peak.append(peak_up[ti, cls].cpu().to(torch.float16).numpy())
                selected_score_map.append(score_up[ti, cls].cpu().to(torch.float16).numpy())
            offset += n

    energy_low = np.concatenate(energy_low_parts, axis=0)[:total].astype(np.float32)
    peak_low = np.concatenate(peak_low_parts, axis=0)[:total].astype(np.float32)
    activity_prob = np.concatenate(activity_parts, axis=0)[:total].astype(np.float32)
    raw_energy_sel = np.stack(selected_raw_energy[:total]).astype(np.float32)
    raw_peak_sel = np.stack(selected_raw_peak[:total]).astype(np.float32)
    score_sel = np.stack(selected_score_map[:total]).astype(np.float32)

    by_frame = annotations_by_frame(annotations)
    rows: list[dict[str, Any]] = []
    post_maps: list[np.ndarray] = []
    for i in range(total):
        frame = start0 + i
        raw_score = score_sel[i]
        raw_y, raw_x = np.unravel_index(int(np.argmax(raw_score)), raw_score.shape)
        raw_class = int(score_sel[i].reshape(1, -1).argmax() // (image_h * image_w))
        class_max = energy_low[i].reshape(num_classes, -1).max(axis=1)
        peak_max = peak_low[i].reshape(num_classes, -1).max(axis=1)
        score_bound = 0.65 * class_max + 0.35 * peak_max
        raw_class = int(np.argmax(score_bound))
        events = by_frame.get(frame, [])
        pmap = postprocess_map(events, image_h, image_w)
        post_maps.append(pmap)
        if pmap.max() > 0:
            post_y, post_x = np.unravel_index(int(np.argmax(pmap)), pmap.shape)
            post_v = float(pmap[post_y, post_x])
        else:
            post_y = post_x = -1
            post_v = 0.0
        all_points: list[tuple[float, float, float]] = []
        for ann in events:
            all_points.extend(iter_points(ann))
        post_cx, post_cy = centroid(all_points)
        rows.append(
            {
                "frame": frame,
                "raw_top_class": raw_class,
                "raw_argmax_x": int(raw_x),
                "raw_argmax_y": int(raw_y),
                "raw_score_max": float(raw_score[raw_y, raw_x]),
                "raw_energy_max": float(raw_energy_sel[i].max()),
                "raw_peak_max": float(raw_peak_sel[i].max()),
                "activity_top_class": int(np.argmax(activity_prob[i])),
                "activity_top_prob": float(activity_prob[i].max()),
                "activity_class5_prob": float(activity_prob[i, 5]) if activity_prob.shape[1] > 5 else 0.0,
                "post_num_events": len(events),
                "post_top_category": int(events[0].get("category_id", -1)) if events else -1,
                "post_top_score": float(events[0].get("score", 0.0)) if events else 0.0,
                "post_centroid_x": post_cx,
                "post_centroid_y": post_cy,
                "post_argmax_x": int(post_x),
                "post_argmax_y": int(post_y),
                "post_argmax_value": post_v,
                "post_nonzero_area": int(np.count_nonzero(pmap > 0)),
            }
        )

    raw_l1 = [0.0]
    raw_l2 = [0.0]
    peak_l1 = [0.0]
    post_l1 = [0.0]
    post_l2 = [0.0]
    activity_l1 = [0.0]
    for i in range(1, total):
        diff = raw_energy_sel[i] - raw_energy_sel[i - 1]
        raw_l1.append(float(np.abs(diff).mean()))
        raw_l2.append(float(np.sqrt(np.square(diff).mean())))
        peak_l1.append(float(np.abs(raw_peak_sel[i] - raw_peak_sel[i - 1]).mean()))
        pdiff = post_maps[i] - post_maps[i - 1]
        post_l1.append(float(np.abs(pdiff).mean()))
        post_l2.append(float(np.sqrt(np.square(pdiff).mean())))
        activity_l1.append(float(np.abs(activity_prob[i] - activity_prob[i - 1]).mean()))
    for row, a, b, c, d, e, f in zip(rows, raw_l1, raw_l2, peak_l1, post_l1, post_l2, activity_l1):
        row["raw_energy_l1_from_prev"] = a
        row["raw_energy_l2_from_prev"] = b
        row["raw_peak_l1_from_prev"] = c
        row["post_l1_from_prev"] = d
        row["post_l2_from_prev"] = e
        row["activity_l1_from_prev"] = f

    csv_path = out_dir / "raw_vs_postprocess_frame_stats.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    post_stack = np.stack(post_maps).astype(np.float16)
    np.savez_compressed(
        out_dir / "raw_vs_postprocess_dump.npz",
        raw_energy_prob_low=energy_low.astype(np.float16),
        raw_peak_prob_low=peak_low.astype(np.float16),
        activity_prob=activity_prob.astype(np.float16),
        raw_selected_energy_up=raw_energy_sel.astype(np.float16),
        raw_selected_peak_up=raw_peak_sel.astype(np.float16),
        raw_selected_score_up=score_sel.astype(np.float16),
        postprocess_map=post_stack,
        frame_stats=np.asarray([[r["frame"], r["raw_top_class"], r["raw_argmax_x"], r["raw_argmax_y"], r["post_argmax_x"], r["post_argmax_y"]] for r in rows], dtype=np.float32),
    )

    frame_ids = [int(r["frame"]) for r in rows]
    save_plot(
        out_dir / "raw_post_argmax_over_time.png",
        frame_ids,
        [
            ("raw_x", [float(r["raw_argmax_x"]) for r in rows]),
            ("raw_y", [float(r["raw_argmax_y"]) for r in rows]),
            ("post_x", [float(r["post_argmax_x"]) for r in rows]),
            ("post_y", [float(r["post_argmax_y"]) for r in rows]),
        ],
        "pixel",
    )
    save_plot(out_dir / "raw_post_diff_over_time.png", frame_ids, [("raw_energy_L1", raw_l1), ("post_L1", post_l1), ("activity_L1", activity_l1)], "mean abs diff")
    save_plot(
        out_dir / "raw_class_activity_over_time.png",
        frame_ids,
        [
            ("activity top", [float(r["activity_top_prob"]) for r in rows]),
            ("activity class5", [float(r["activity_class5_prob"]) for r in rows]),
            ("raw score max", [float(r["raw_score_max"]) for r in rows]),
        ],
        "prob/score",
    )
    for local_i in sorted({0, min(25, total - 1), min(50, total - 1), min(75, total - 1), total - 1}):
        colorize_map(raw_energy_sel[local_i]).save(out_dir / f"raw_energy_frame_{frame_ids[local_i]:06d}.png")
        colorize_map(raw_peak_sel[local_i]).save(out_dir / f"raw_peak_frame_{frame_ids[local_i]:06d}.png")
        colorize_map(post_maps[local_i]).save(out_dir / f"postprocess_frame_{frame_ids[local_i]:06d}.png")

    raw_argmax_unique = len({(int(r["raw_argmax_x"]), int(r["raw_argmax_y"])) for r in rows})
    post_argmax_unique = len({(int(r["post_argmax_x"]), int(r["post_argmax_y"])) for r in rows})
    raw_classes = Counter(int(r["raw_top_class"]) for r in rows)
    post_classes = Counter(int(r["post_top_category"]) for r in rows)
    raw_boundary = sum(1 for r in rows if int(r["raw_argmax_x"]) <= 20 or int(r["raw_argmax_x"]) >= 340)
    post_boundary = sum(1 for r in rows if int(r["post_argmax_x"]) <= 20 or int(r["post_argmax_x"]) >= 340)
    raw_numeric_changes = bool(mean(raw_l1[1:]) > 1e-4 if total > 1 else False)
    raw_x_std = float(np.std([float(r["raw_argmax_x"]) for r in rows]))
    raw_y_std = float(np.std([float(r["raw_argmax_y"]) for r in rows]))
    post_x_std = float(np.std([float(r["post_argmax_x"]) for r in rows]))
    post_y_std = float(np.std([float(r["post_argmax_y"]) for r in rows]))
    raw_spatial_static = bool(raw_argmax_unique <= max(3, int(total * 0.03)) and raw_x_std < 2.0 and raw_y_std < 2.0)
    post_static = bool(post_argmax_unique <= max(3, int(total * 0.03)) and np.nanstd([float(r["post_centroid_x"]) for r in rows]) < 2.0)
    report = [
        "# Raw Vs Postprocess Report",
        "",
        f"Config: `{Path(args.config).expanduser().resolve()}`",
        f"Checkpoint: `{Path(args.checkpoint).expanduser().resolve()}`",
        f"Sequence: `{record.split_dir}/{record.sequence}`",
        f"Frames analyzed: {start0} to {start0 + total - 1}",
        f"Checkpoint epoch/step: {ckpt.get('epoch')} / {ckpt.get('step')}",
        "",
        "## Summary",
        "",
        f"- Raw top-class distribution: `{dict(raw_classes)}`",
        f"- Postprocess category distribution: `{dict(post_classes)}`",
        f"- Raw argmax unique positions: {raw_argmax_unique}",
        f"- Postprocess argmax unique positions: {post_argmax_unique}",
        f"- Raw argmax x/y std: {raw_x_std:.3f} / {raw_y_std:.3f}",
        f"- Postprocess argmax x/y std: {post_x_std:.3f} / {post_y_std:.3f}",
        f"- Raw boundary argmax frames: {raw_boundary}/{total}",
        f"- Postprocess boundary argmax frames: {post_boundary}/{total}",
        f"- Raw selected-energy frame-to-frame L1 mean/max: {mean(raw_l1[1:]) if total > 1 else 0.0:.8f} / {max(raw_l1[1:]) if total > 1 else 0.0:.8f}",
        f"- Raw peak frame-to-frame L1 mean/max: {mean(peak_l1[1:]) if total > 1 else 0.0:.8f} / {max(peak_l1[1:]) if total > 1 else 0.0:.8f}",
        f"- Activity frame-to-frame L1 mean/max: {mean(activity_l1[1:]) if total > 1 else 0.0:.8f} / {max(activity_l1[1:]) if total > 1 else 0.0:.8f}",
        f"- Postprocess map frame-to-frame L1 mean/max: {mean(post_l1[1:]) if total > 1 else 0.0:.8f} / {max(post_l1[1:]) if total > 1 else 0.0:.8f}",
        f"- Postprocess score mean/std: {mean([float(r['post_top_score']) for r in rows]):.6f} / {pstdev([float(r['post_top_score']) for r in rows]) if len(rows) > 1 else 0.0:.6f}",
        "",
        "## Diagnosis",
        "",
        f"- raw_energy_map_has_numeric_frame_changes: {raw_numeric_changes}",
        f"- raw_energy_map_spatially_static: {raw_spatial_static}",
        f"- raw_energy_map_spatially_collapsed_to_boundary: {raw_spatial_static and raw_boundary == total}",
        f"- raw_peak_map_dynamic_by_L1: {mean(peak_l1[1:]) > 1e-4 if total > 1 else False}",
        f"- class_probability_dynamic_by_L1: {mean(activity_l1[1:]) > 1e-4 if total > 1 else False}",
        f"- postprocess_spatially_static: {post_static}",
        f"- postprocess_reflects_raw_fixed_peak: {raw_spatial_static and post_static}",
        f"- postprocess_turns_spatially_dynamic_raw_into_static: {raw_numeric_changes and (not raw_spatial_static) and post_static}",
        f"- threshold_or_fallback_suspect: {raw_numeric_changes and (not raw_spatial_static) and post_static}",
        f"- fixed_boundary_prior_suspect: {raw_boundary == total and post_boundary == total}",
        "",
        "No fixed fallback blob was invoked by this script; postprocess annotations come from `outputs_to_annotations`.",
        "",
        "## Artifacts",
        "",
        f"- Frame stats CSV: `{csv_path}`",
        f"- Tensor dump: `{out_dir / 'raw_vs_postprocess_dump.npz'}`",
        "- Plots: `raw_post_argmax_over_time.png`, `raw_post_diff_over_time.png`, `raw_class_activity_over_time.png`",
        "",
    ]
    (out_dir / "raw_vs_postprocess_report.md").write_text("\n".join(report), encoding="utf-8")
    print(out_dir / "raw_vs_postprocess_report.md")


if __name__ == "__main__":
    main()
