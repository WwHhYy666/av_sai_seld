from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

import cv2
import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw, ImageFont

from av_seld.data.audio_features import extract_features_for_segment, load_audio_cache_segment, wav_duration_seconds
from av_seld.data.dataset import SequenceRecord, discover_sequences
from av_seld.data.video_features import find_visual_cache_file, load_visual_cache_segment
from av_seld.evaluation.validate_json import validate_file
from av_seld.models import build_model
from av_seld.models.postprocess import outputs_to_annotations, write_json
from av_seld.utils.config import load_config
from av_seld.utils.geometry import px_to_azel


CATEGORY_NAMES = [
    "female speech",
    "male speech",
    "clapping",
    "telephone",
    "laughter",
    "domestic sounds",
    "footsteps",
    "door",
    "music",
    "musical instrument",
    "water tap",
    "bell",
    "knock",
]

CLASS_COLORS = [
    (238, 75, 87),
    (65, 145, 255),
    (248, 185, 53),
    (105, 211, 126),
    (209, 113, 255),
    (255, 131, 64),
    (82, 222, 214),
    (179, 201, 69),
    (255, 93, 180),
    (147, 132, 255),
    (64, 186, 255),
    (255, 224, 101),
    (166, 232, 121),
]


@dataclass
class PredictionStats:
    num_annotations: int
    num_frames: int
    num_categories: int
    score_mean: float
    score_std: float
    max_score: float
    max_frame: int
    weak: bool


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def resolve_postprocess_mode(value: str) -> str:
    aliases = {
        "region_aware": "contour_region_points",
        "contour": "contour_region_points",
        "contour_region_points": "contour_region_points",
        "gaussian": "gaussian_blob_region",
        "gaussian_blob_region": "gaussian_blob_region",
        "topk": "topk_points_only",
        "topk_points_only": "topk_points_only",
    }
    key = value.lower()
    if key not in aliases:
        raise ValueError(f"Unknown postprocess mode {value!r}. Expected one of {sorted(aliases)}")
    return aliases[key]


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def class_name(category_id: int) -> str:
    if 0 <= category_id < len(CATEGORY_NAMES):
        return f"{category_id}: {CATEGORY_NAMES[category_id]}"
    return f"{category_id}: class {category_id}"


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont, fill=(240, 243, 246)) -> None:
    x, y = xy
    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def find_sequence_record(cfg: dict[str, Any], sequence: str, video_path: str | None, audio_path: str | None) -> SequenceRecord:
    cfg_probe = copy.deepcopy(cfg)
    cfg_probe.setdefault("data", {})["scan_label_max_frame"] = False
    records: list[SequenceRecord] = []
    for split in ("test", "train"):
        try:
            records.extend(discover_sequences(cfg_probe, split))
        except FileNotFoundError:
            continue
    matches = [record for record in records if record.sequence == sequence]
    if video_path:
        video_p = Path(video_path).expanduser().resolve()
        matches = [record for record in matches if record.video_path and record.video_path.resolve() == video_p] or matches
    if matches:
        record = matches[0]
        if video_path:
            record.video_path = Path(video_path).expanduser().resolve()
        if audio_path:
            record.audio_path = Path(audio_path).expanduser().resolve()
            record.duration_sec = wav_duration_seconds(record.audio_path)
        return record

    if not video_path or not audio_path:
        raise FileNotFoundError(f"Could not discover sequence {sequence!r}; pass --video_path and --audio_path explicitly.")
    audio_p = Path(audio_path).expanduser().resolve()
    video_p = Path(video_path).expanduser().resolve()
    split_dir = audio_p.parent.name
    cache_root = Path(cfg.get("data", {}).get("visual_cache_root") or cfg.get("visual_cache_root") or "").expanduser()
    visual_cache = find_visual_cache_file(cache_root, split_dir, sequence)
    if visual_cache is None:
        raise FileNotFoundError(f"Could not find visual cache for {split_dir}/{sequence}")
    duration = wav_duration_seconds(audio_p)
    dummy_label = Path(cfg.get("labels_root", ".")) / split_dir / f"{sequence}_std.json"
    return SequenceRecord(
        sequence=sequence,
        split_dir=split_dir,
        label_path=dummy_label,
        audio_path=audio_p,
        video_path=video_p,
        visual_cache_path=visual_cache,
        max_label_frame=max(0, int(round(duration * int(cfg.get("fps", 10)))) - 1),
        duration_sec=duration,
    )


def load_model_checked(cfg: dict[str, Any], checkpoint: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    model = build_model(cfg).to(device).eval()
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("model", ckpt)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        message = {
            "missing_keys": result.missing_keys,
            "unexpected_keys": result.unexpected_keys,
            "checkpoint": str(checkpoint),
        }
        raise RuntimeError(f"Checkpoint state_dict mismatch: {json.dumps(message, indent=2)}")
    return model, ckpt


def run_sequence_inference(
    cfg: dict[str, Any],
    checkpoint: Path,
    record: SequenceRecord,
    pred_json: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_checked(cfg, checkpoint, device)
    chunk = int(cfg.get("data", {}).get("chunk_frames", 96))
    fps = int(cfg.get("fps", 10))
    total = max(1, int(round(record.duration_sec * fps)))
    annotations: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, total, chunk):
            n = min(chunk, total - start)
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
            outputs = model(
                audio.unsqueeze(0).to(device),
                visual_pack["visual"].unsqueeze(0).to(device),
                visual_pack["visual_mask"].unsqueeze(0).to(device),
                visual_pack["visual_tokens"].unsqueeze(0).to(device),
                visual_pack["visual_token_mask"].unsqueeze(0).to(device),
                visual_pack["heatmap_embedding"].unsqueeze(0).to(device),
            )
            annotations.extend(outputs_to_annotations(outputs, start_frame=start, cfg=cfg))
    write_json(pred_json, annotations)
    return annotations, {
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_metrics": ckpt.get("metrics", {}),
        "device": str(device),
    }


def load_annotations(pred_json: Path) -> list[dict[str, Any]]:
    with pred_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    annotations = data.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError(f"{pred_json} does not contain a valid annotations list")
    return [ann for ann in annotations if isinstance(ann, dict)]


def prediction_stats(annotations: list[dict[str, Any]], start_frame: int = 0, end_frame: int | None = None) -> PredictionStats:
    selected = []
    for ann in annotations:
        try:
            frame = int(ann.get("metadata_frame_index", -1))
        except Exception:
            continue
        if frame < start_frame:
            continue
        if end_frame is not None and frame >= end_frame:
            continue
        selected.append(ann)
    scores = [float(ann.get("score", 0.0)) for ann in selected]
    frames = {int(ann.get("metadata_frame_index", -1)) for ann in selected}
    cats = {int(ann.get("category_id", -1)) for ann in selected}
    max_frame = start_frame
    max_score = 0.0
    if scores:
        best = max(selected, key=lambda item: float(item.get("score", 0.0)))
        max_score = float(best.get("score", 0.0))
        max_frame = int(best.get("metadata_frame_index", start_frame))
    score_std = pstdev(scores) if len(scores) > 1 else 0.0
    weak = (not selected) or (len(cats) <= 1 and score_std < 0.002) or (scores and max(scores) < 0.45)
    return PredictionStats(
        num_annotations=len(selected),
        num_frames=len(frames),
        num_categories=len(cats),
        score_mean=mean(scores) if scores else 0.0,
        score_std=score_std,
        max_score=max_score,
        max_frame=max_frame,
        weak=weak,
    )


def annotations_by_frame(annotations: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for ann in annotations:
        try:
            frame = int(ann["metadata_frame_index"])
        except Exception:
            continue
        by_frame.setdefault(frame, []).append(ann)
    for items in by_frame.values():
        items.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return by_frame


def event_peak(ann: dict[str, Any]) -> tuple[float, float, float]:
    points: list[list[float]] = []
    for poly in ann.get("segmentation", []) or []:
        if isinstance(poly, list):
            points.extend(pt for pt in poly if isinstance(pt, list) and len(pt) >= 3)
    if not points:
        return 0.0, 0.0, 0.0
    peak = max(points, key=lambda pt: float(pt[2]))
    return float(peak[0]), float(peak[1]), float(peak[2])


def event_debug_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {
            "num_pred_events": 0,
            "top_category": -1,
            "top_score": 0.0,
            "centroid_x": float("nan"),
            "centroid_y": float("nan"),
            "peak_x": -1.0,
            "peak_y": -1.0,
            "peak_energy": 0.0,
            "energy_nonzero_area": 0,
        }
    top = events[0]
    all_points: list[list[float]] = []
    occupied: set[tuple[int, int]] = set()
    for ann in events:
        for poly in ann.get("segmentation", []) or []:
            if not isinstance(poly, list):
                continue
            for pt in poly:
                if not isinstance(pt, list) or len(pt) < 3:
                    continue
                try:
                    x = float(pt[0])
                    y = float(pt[1])
                    v = float(pt[2])
                except (TypeError, ValueError):
                    continue
                all_points.append([x, y, max(0.0, v)])
                occupied.add((int(round(x)) % 360, int(np.clip(round(y), 0, 179))))
    if all_points:
        weights = np.asarray([p[2] for p in all_points], dtype=np.float64)
        if float(weights.sum()) <= 0.0:
            weights = np.ones(len(all_points), dtype=np.float64)
        xs = np.asarray([p[0] for p in all_points], dtype=np.float64)
        ys = np.asarray([p[1] for p in all_points], dtype=np.float64)
        cx = float(np.average(xs, weights=weights))
        cy = float(np.average(ys, weights=weights))
    else:
        cx = cy = float("nan")
    peak_x, peak_y, peak_energy = event_peak(top)
    return {
        "num_pred_events": len(events),
        "top_category": int(top.get("category_id", -1)),
        "top_score": float(top.get("score", 0.0)),
        "centroid_x": cx,
        "centroid_y": cy,
        "peak_x": peak_x,
        "peak_y": peak_y,
        "peak_energy": peak_energy,
        "energy_nonzero_area": len(occupied),
    }


def make_energy_map(events: list[dict[str, Any]], show_labels: bool, show_scores: bool, show_legend: bool) -> tuple[np.ndarray, list[str]]:
    height, width = 180, 360
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[:, :] = (18, 22, 29)
    for x in range(0, width, 30):
        cv2.line(base, (x, 0), (x, height - 1), (45, 51, 63), 1)
    for y in range(0, height, 30):
        cv2.line(base, (0, y), (width - 1, y), (45, 51, 63), 1)
    cv2.line(base, (0, height // 2), (width - 1, height // 2), (72, 80, 94), 1)
    lines: list[str] = []

    if not events:
        img = Image.fromarray(base)
        draw = ImageDraw.Draw(img)
        draw_text(draw, (92, 78), "No predicted event", load_font(16), fill=(235, 238, 242))
        return np.asarray(img), ["No predicted event"]

    class_maps: dict[int, np.ndarray] = {}
    for ann in events:
        cid = int(ann.get("category_id", -1))
        canvas = class_maps.setdefault(cid, np.zeros((height, width), dtype=np.float32))
        for poly in ann.get("segmentation", []) or []:
            if not isinstance(poly, list):
                continue
            for pt in poly:
                if not isinstance(pt, list) or len(pt) < 3:
                    continue
                x = int(round(float(pt[0]))) % width
                y = int(np.clip(round(float(pt[1])), 0, height - 1))
                intensity = float(np.clip(float(pt[2]), 0.0, 1.0))
                radius = max(2, int(round(3 + 5 * intensity)))
                cv2.circle(canvas, (x, y), radius, intensity, thickness=-1)
                if x < radius:
                    cv2.circle(canvas, (x + width, y), radius, intensity, thickness=-1)
                if x > width - radius - 1:
                    cv2.circle(canvas, (x - width, y), radius, intensity, thickness=-1)

    rgb = base.astype(np.float32)
    for cid, canvas in class_maps.items():
        canvas = cv2.GaussianBlur(np.clip(canvas, 0.0, 1.0), (0, 0), 4.0)
        canvas = np.clip(canvas / max(canvas.max(), 1e-6), 0.0, 1.0) * np.clip(canvas.max(), 0.0, 1.0)
        color = np.asarray(CLASS_COLORS[cid % len(CLASS_COLORS)], dtype=np.float32)
        alpha = np.clip(canvas[..., None] * 0.95, 0.0, 0.95)
        rgb = rgb * (1.0 - alpha) + color[None, None, :] * alpha
        contours, _ = cv2.findContours((canvas > 0.15).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, tuple(int(v) for v in color.tolist()), 1)

    out = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    font = load_font(12)
    small = load_font(10)
    for ann in events[:6]:
        cid = int(ann.get("category_id", -1))
        score = float(ann.get("score", 0.0))
        x, y, peak_energy = event_peak(ann)
        az, el = px_to_azel(x, y)
        color = CLASS_COLORS[cid % len(CLASS_COLORS)]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 255, 255), width=2)
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
        label = class_name(cid) if show_labels else f"class {cid}"
        if show_scores:
            label = f"{label} {score:.2f}"
        draw_text(draw, (int(min(width - 140, max(4, x + 6))), int(max(4, y - 12))), label, small, fill=(245, 246, 248))
        lines.append(f"{label}, peak=({az:+.1f} az, {el:+.1f} el), energy={peak_energy:.2f}")
    if show_legend:
        draw.rectangle((5, 5, 112, 22), fill=(10, 12, 16))
        draw_text(draw, (10, 8), "360x180 energy", font, fill=(238, 240, 244))
    return np.asarray(img), lines


def read_video_frame(cap: cv2.VideoCapture, src_fps: float, t_sec: float, fallback_shape: tuple[int, int] = (320, 640)) -> np.ndarray:
    if src_fps and src_fps > 0:
        frame_idx = int(round(t_sec * src_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000.0)
    ok, frame = cap.read()
    if not ok or frame is None:
        h, w = fallback_shape
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        cv2.putText(frame, "Video frame unavailable", (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def compose_frame(
    video_rgb: np.ndarray,
    map_rgb: np.ndarray,
    event_lines: list[str],
    sequence: str,
    checkpoint_name: str,
    frame_index: int,
    t_sec: float,
    weak: bool,
    show_scores: bool,
) -> Image.Image:
    panel_w, panel_h = 640, 320
    header_h, footer_h = 58, 102
    canvas = Image.new("RGB", (panel_w * 2, header_h + panel_h + footer_h), (12, 15, 20))
    video_img = Image.fromarray(video_rgb).resize((panel_w, panel_h), Image.Resampling.BICUBIC)
    map_img = Image.fromarray(map_rgb).resize((panel_w, panel_h), Image.Resampling.NEAREST)
    canvas.paste(video_img, (0, header_h))
    canvas.paste(map_img, (panel_w, header_h))
    draw = ImageDraw.Draw(canvas)
    font_big = load_font(18)
    font = load_font(14)
    small = load_font(12)
    draw.rectangle((0, 0, panel_w * 2, header_h), fill=(18, 23, 31))
    draw_text(draw, (18, 10), f"{sequence} | {checkpoint_name}", font_big, fill=(248, 249, 250))
    draw_text(draw, (18, 34), "Prediction only, no ground truth overlay", small, fill=(204, 213, 224))
    draw_text(draw, (panel_w + 18, 34), f"t={t_sec:.1f}s | frame={frame_index}", small, fill=(204, 213, 224))
    draw.rectangle((0, header_h, panel_w * 2, header_h + 24), fill=(0, 0, 0))
    draw_text(draw, (12, header_h + 4), "Original video_dev frame", small, fill=(230, 235, 241))
    draw_text(draw, (panel_w + 12, header_h + 4), "Model acoustic semantic energy map", small, fill=(230, 235, 241))
    footer_y = header_h + panel_h
    draw.rectangle((0, footer_y, panel_w * 2, footer_y + footer_h), fill=(18, 23, 31))
    if weak:
        draw_text(draw, (18, footer_y + 10), "Weak prediction after first training; visualization shows model output only.", font, fill=(255, 198, 88))
    if event_lines:
        draw_text(draw, (18, footer_y + 34), "Predicted events:", small, fill=(236, 240, 245))
        for i, line in enumerate(event_lines[:3]):
            if len(line) > 135:
                line = line[:132] + "..."
            draw_text(draw, (18, footer_y + 52 + i * 15), line, small, fill=(216, 225, 235))
    else:
        draw_text(draw, (18, footer_y + 44), "Predicted events: none", small, fill=(216, 225, 235))
    if show_scores:
        draw_text(draw, (panel_w + 18, footer_y + 12), "Scores and intensities come from prediction JSON.", small, fill=(204, 213, 224))
    return canvas


def write_audio_segment(audio_path: Path, output: Path, start_sec: float, duration_sec: float) -> dict[str, Any]:
    info = sf.info(str(audio_path))
    start = int(round(start_sec * info.samplerate))
    frames = int(round(duration_sec * info.samplerate))
    data, sr = sf.read(str(audio_path), start=start, frames=frames, always_2d=True, dtype="float32")
    if data.shape[0] < frames:
        pad = np.zeros((frames - data.shape[0], data.shape[1]), dtype=np.float32)
        data = np.concatenate([data, pad], axis=0)
    if data.shape[1] == 1:
        stereo = np.repeat(data[:, :1], 2, axis=1)
    elif data.shape[1] == 2:
        stereo = data[:, :2]
    else:
        left = data[:, 0::2].mean(axis=1)
        right = data[:, 1::2].mean(axis=1)
        stereo = np.stack([left, right], axis=1)
    stereo = np.clip(stereo, -1.0, 1.0)
    sf.write(str(output), stereo, sr)
    return {"sample_rate": sr, "channels_in": info.channels, "channels_out": 2, "frames": int(stereo.shape[0])}


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def ffprobe_summary(ffprobe: str, mp4_path: Path) -> tuple[dict[str, Any], str]:
    result = run_command([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4_path)])
    data = json.loads(result.stdout)
    return data, result.stdout


def verify_mp4(ffprobe: str, mp4_path: Path) -> dict[str, Any]:
    probe, raw = ffprobe_summary(ffprobe, mp4_path)
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})
    cap = cv2.VideoCapture(str(mp4_path))
    ok, frame = cap.read()
    cap.release()
    return {
        "path": str(mp4_path),
        "file_size_bytes": mp4_path.stat().st_size if mp4_path.exists() else 0,
        "video_codec": video.get("codec_name"),
        "video_pix_fmt": video.get("pix_fmt"),
        "video_avg_frame_rate": video.get("avg_frame_rate"),
        "video_duration": video.get("duration") or probe.get("format", {}).get("duration"),
        "audio_codec": audio.get("codec_name"),
        "audio_sample_rate": audio.get("sample_rate"),
        "audio_channels": audio.get("channels"),
        "opencv_first_frame_ok": bool(ok and frame is not None and frame.size > 0),
        "ffprobe_raw": raw,
    }


def write_validation_report(path: Path, validation: dict[str, Any], commands: list[list[str]]) -> None:
    lines = [
        "# MP4 Validation Report",
        "",
        f"Path: `{validation['path']}`",
        f"File size bytes: {validation['file_size_bytes']}",
        f"Video codec: {validation['video_codec']}",
        f"Pixel format: {validation['video_pix_fmt']}",
        f"Video frame rate: {validation['video_avg_frame_rate']}",
        f"Duration: {validation['video_duration']}",
        f"Audio codec: {validation['audio_codec']}",
        f"Audio sample rate: {validation['audio_sample_rate']}",
        f"Audio channels: {validation['audio_channels']}",
        f"OpenCV first frame readable: {validation['opencv_first_frame_ok']}",
        "",
        "## Commands",
        "",
    ]
    lines.extend("`" + " ".join(cmd) + "`" for cmd in commands)
    lines.extend(["", "## ffprobe JSON", "", "```json", validation["ffprobe_raw"].strip(), "```", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def make_demo(
    cfg: dict[str, Any],
    record: SequenceRecord,
    annotations: list[dict[str, Any]],
    checkpoint: Path,
    output: Path,
    start_sec: float,
    duration_sec: float,
    fps: int,
    show_labels: bool,
    show_scores: bool,
    show_legend: bool,
) -> dict[str, Any]:
    if record.video_path is None:
        raise FileNotFoundError(f"No video path for {record.split_dir}/{record.sequence}")
    out_dir = output.parent
    frame_dir = out_dir / "demo_frames"
    rendered_dir = out_dir / "rendered_maps"
    debug_dir = out_dir / "debug_frames"
    temp_dir = out_dir / "_tmp"
    for directory in (frame_dir, rendered_dir, debug_dir, temp_dir):
        directory.mkdir(parents=True, exist_ok=True)
    by_frame = annotations_by_frame(annotations)
    start_frame = int(round(start_sec * fps))
    total_frames = max(1, int(round(duration_sec * fps)))
    end_frame = start_frame + total_frames
    stats = prediction_stats(annotations, start_frame=start_frame, end_frame=end_frame)

    cap = cv2.VideoCapture(str(record.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {record.video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    strongest_frame = stats.max_frame
    debug_frames = {start_frame, start_frame + 5 * fps, start_frame + 10 * fps, start_frame + 15 * fps, strongest_frame}
    debug_frames = {frame for frame in debug_frames if start_frame <= frame < end_frame}
    written_debug: list[str] = []
    debug_rows: list[dict[str, Any]] = []
    for i in range(total_frames):
        frame_index = start_frame + i
        t_sec = frame_index / float(fps)
        video_frame_idx = int(round(t_sec * src_fps)) if src_fps and src_fps > 0 else -1
        video_rgb = read_video_frame(cap, src_fps, t_sec)
        events = by_frame.get(frame_index, [])
        summary = event_debug_summary(events)
        debug_rows.append(
            {
                "demo_frame_idx": i,
                "video_frame_idx": video_frame_idx,
                "pred_frame_idx": frame_index,
                "t_sec": f"{t_sec:.4f}",
                **summary,
            }
        )
        map_rgb, event_lines = make_energy_map(events, show_labels=show_labels, show_scores=show_scores, show_legend=show_legend)
        rendered_path = rendered_dir / f"map_{i:06d}.png"
        Image.fromarray(map_rgb).save(rendered_path)
        composed = compose_frame(
            video_rgb,
            map_rgb,
            event_lines,
            record.sequence,
            checkpoint.name,
            frame_index,
            t_sec,
            stats.weak,
            show_scores,
        )
        frame_path = frame_dir / f"frame_{i:06d}.png"
        composed.save(frame_path)
        if frame_index in debug_frames:
            debug_path = debug_dir / f"debug_frame_{frame_index:06d}_t{t_sec:05.1f}s.png"
            composed.save(debug_path)
            written_debug.append(str(debug_path))
    cap.release()

    frame_debug_csv = out_dir / "frame_prediction_debug.csv"
    if debug_rows:
        with frame_debug_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(debug_rows[0].keys()))
            writer.writeheader()
            writer.writerows(debug_rows)

    temp_video = temp_dir / "temp_video_no_audio.mp4"
    temp_audio = temp_dir / "temp_audio.wav"
    audio_info = write_audio_segment(record.audio_path, temp_audio, start_sec, duration_sec)
    ffmpeg = str(cfg.get("ffmpeg") or "ffmpeg")
    ffprobe = str(cfg.get("ffprobe") or "ffprobe")
    encode_cmd = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%06d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        str(temp_video),
    ]
    mux_cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(temp_video),
        "-i",
        str(temp_audio),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output),
    ]
    run_command(encode_cmd)
    run_command(mux_cmd)
    validation = verify_mp4(ffprobe, output)
    write_validation_report(out_dir / "mp4_validation_report.txt", validation, [encode_cmd, mux_cmd])
    return {
        "stats": stats.__dict__,
        "audio_info": audio_info,
        "debug_frames": written_debug,
        "validation": {k: v for k, v in validation.items() if k != "ffprobe_raw"},
        "frame_dir": str(frame_dir),
        "rendered_dir": str(rendered_dir),
        "frame_debug_csv": str(frame_debug_csv),
    }


def write_demo_report(
    path: Path,
    record: SequenceRecord,
    pred_json: Path,
    checkpoint: Path,
    cfg_path: Path,
    start_sec: float,
    duration_sec: float,
    fps: int,
    inference_meta: dict[str, Any],
    demo_meta: dict[str, Any],
    validation_summary: dict[str, Any],
) -> None:
    stats = demo_meta["stats"]
    lines = [
        "# Demo Generation Report",
        "",
        f"Sequence: `{record.split_dir}/{record.sequence}`",
        f"Config: `{cfg_path}`",
        f"Checkpoint: `{checkpoint}`",
        f"Prediction JSON: `{pred_json}`",
        f"Video: `{record.video_path}`",
        f"Audio: `{record.audio_path}`",
        f"Visual cache: `{record.visual_cache_path}`",
        f"Clip: start={start_sec:.2f}s, duration={duration_sec:.2f}s, fps={fps}",
        "",
        "The right-side energy map is rendered only from model predictions in the prediction JSON. No ground truth overlay is used.",
        "",
        "## Prediction Stats",
        "",
        f"- annotations in clip: {stats['num_annotations']}",
        f"- predicted frames in clip: {stats['num_frames']}",
        f"- predicted categories in clip: {stats['num_categories']}",
        f"- score mean/std/max: {stats['score_mean']:.6f} / {stats['score_std']:.6f} / {stats['max_score']:.6f}",
        f"- weak prediction flag: {stats['weak']}",
        "- weak prediction note: Weak prediction after first training; visualization shows model output only." if stats["weak"] else "- weak prediction note: n/a",
        "",
        "## Inference Metadata",
        "",
        "```json",
        json.dumps(inference_meta, indent=2, default=str),
        "```",
        "",
        "## MP4 Validation",
        "",
        "```json",
        json.dumps(validation_summary, indent=2, default=str),
        "```",
        "",
        "## Debug Artifacts",
        "",
        f"- frame prediction mapping CSV: `{demo_meta.get('frame_debug_csv')}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an AV-SELD prediction-only demo MP4.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--video_path", default=None)
    parser.add_argument("--audio_path", default=None)
    parser.add_argument("--pred_json", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start_sec", type=float, default=0.0)
    parser.add_argument("--duration_sec", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--layout", choices=["side_by_side"], default="side_by_side")
    parser.add_argument("--postprocess_mode", default="region_aware")
    parser.add_argument("--show_labels", type=str_to_bool, default=True)
    parser.add_argument("--show_scores", type=str_to_bool, default=True)
    parser.add_argument("--show_legend", type=str_to_bool, default=True)
    parser.add_argument("--verify_mp4", type=str_to_bool, default=True)
    args = parser.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_config(cfg_path)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("postprocess", {})["export_mode"] = resolve_postprocess_mode(args.postprocess_mode)
    cfg["fps"] = int(args.fps)

    record = find_sequence_record(cfg, args.sequence, args.video_path, args.audio_path)
    pred_json = Path(args.pred_json).expanduser().resolve() if args.pred_json else output.parent / "pred_json" / f"{record.sequence}.json"
    inference_meta: dict[str, Any] = {"reused_pred_json": False}
    if pred_json.exists():
        annotations = load_annotations(pred_json)
        inference_meta["reused_pred_json"] = True
    else:
        annotations, inference_meta = run_sequence_inference(cfg, checkpoint, record, pred_json)
    ok, errors, json_stats = validate_file(pred_json)
    if not ok:
        raise SystemExit(f"Prediction JSON validation failed for {pred_json}: {errors}")
    inference_meta["json_validation"] = json_stats

    demo_meta = make_demo(
        cfg,
        record,
        annotations,
        checkpoint,
        output,
        start_sec=float(args.start_sec),
        duration_sec=float(args.duration_sec),
        fps=int(args.fps),
        show_labels=bool(args.show_labels),
        show_scores=bool(args.show_scores),
        show_legend=bool(args.show_legend),
    )
    validation_summary = demo_meta["validation"]
    if args.verify_mp4:
        required = {
            "video_codec": "h264",
            "video_pix_fmt": "yuv420p",
            "audio_codec": "aac",
            "opencv_first_frame_ok": True,
        }
        failures = {k: (validation_summary.get(k), v) for k, v in required.items() if validation_summary.get(k) != v}
        if failures:
            raise SystemExit(f"MP4 validation failed: {failures}")

    write_demo_report(
        output.parent / "demo_generation_report.md",
        record,
        pred_json,
        checkpoint,
        cfg_path,
        float(args.start_sec),
        float(args.duration_sec),
        int(args.fps),
        inference_meta,
        demo_meta,
        validation_summary,
    )
    print(json.dumps({"output": str(output), "pred_json": str(pred_json), "validation": validation_summary}, indent=2))


if __name__ == "__main__":
    main()
