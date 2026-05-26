from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from av_seld.data.audio_features import extract_features_for_segment, load_audio_cache_segment
from av_seld.data.dataset import SAISELDSequenceDataset, SequenceRecord, discover_sequences
from av_seld.data.video_features import load_visual_cache_segment
from av_seld.utils.config import load_config


def frame_diffs(x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    if x.shape[0] < 2:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    flat = x.float().reshape(x.shape[0], -1)
    diff = flat[1:] - flat[:-1]
    l1 = diff.abs().mean(dim=1).cpu().numpy()
    l2 = torch.sqrt(diff.square().mean(dim=1)).cpu().numpy()
    return l1, l2


def save_plot(path: Path, values: list[tuple[str, np.ndarray]], ylabel: str) -> None:
    plt.figure(figsize=(10, 4))
    for label, arr in values:
        plt.plot(np.arange(1, len(arr) + 1), arr, label=label, linewidth=1.4)
    plt.xlabel("frame index")
    plt.ylabel(ylabel)
    if len(values) > 1:
        plt.legend(loc="best")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def summarize_arr(arr: np.ndarray) -> str:
    if arr.size == 0:
        return "n/a"
    return f"mean={float(arr.mean()):.8f}, std={float(arr.std()):.8f}, min={float(arr.min()):.8f}, max={float(arr.max()):.8f}, zero_count={int(np.count_nonzero(arr <= 1e-8))}/{arr.size}"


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


def ffprobe_video_info(cfg: dict[str, Any], video_path: Path | None) -> dict[str, Any]:
    if video_path is None or not video_path.exists():
        return {}
    ffprobe = str(cfg.get("ffprobe") or "ffprobe")
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(video_path)],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        data = json.loads(result.stdout)
        stream = (data.get("streams") or [{}])[0]
        frame_rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1"
        try:
            num, den = frame_rate.split("/")
            fps = float(num) / max(float(den), 1e-6)
        except Exception:
            fps = 0.0
        frames = int(stream.get("nb_frames") or 0)
        duration = float(stream.get("duration") or 0.0)
        return {"frame_count": frames, "fps": fps, "duration_sec": duration}
    except Exception as exc:
        return {"ffprobe_error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect per-frame audio and visual feature dynamics for one sequence.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_frames", type=int, default=200)
    parser.add_argument("--start_frame", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(Path(args.config).expanduser().resolve())
    record = find_sequence_record(cfg, args.sequence)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    start = int(args.start_frame)
    n = int(args.num_frames)
    data_cfg = cfg.get("data", {})
    audio = None
    audio_source = "computed"
    if bool(data_cfg.get("use_audio_cache", cfg.get("audio", {}).get("use_cache", False))):
        audio_root = Path(data_cfg.get("audio_cache_root", cfg.get("audio_cache_root", ""))).expanduser()
        audio = load_audio_cache_segment(audio_root, record.split_dir, record.sequence, start, n)
        if audio is not None:
            audio_source = str(audio_root / record.split_dir / f"{record.sequence}.pt")
    if audio is None:
        audio = extract_features_for_segment(record.audio_path, start, n, cfg)

    visual_pack = load_visual_cache_segment(
        record.visual_cache_path,
        start,
        n,
        expected_channels=int(cfg.get("visual", {}).get("heatmap_channels", 24)),
        visual_cfg=cfg.get("visual", {}),
    )
    visual = visual_pack["visual"]
    visual_embedding = visual_pack["heatmap_embedding"]
    visual_mask = visual_pack["visual_mask"]

    audio_l1, audio_l2 = frame_diffs(audio)
    visual_l1, visual_l2 = frame_diffs(visual)
    embedding_l1, embedding_l2 = frame_diffs(visual_embedding)
    save_plot(out_dir / "audio_feature_diff.png", [("audio L1", audio_l1), ("audio L2", audio_l2)], "feature difference")
    save_plot(out_dir / "visual_feature_diff.png", [("heatmap L1", visual_l1), ("embedding L1", embedding_l1)], "feature difference")

    video_info = ffprobe_video_info(cfg, record.video_path)

    dataset_probe = []
    try:
        test_ds = SAISELDSequenceDataset(cfg, "test", training=False)
        matches = [i for i, rec in enumerate(test_ds.records) if rec.sequence == record.sequence and rec.split_dir == record.split_dir]
        if matches:
            item = test_ds[matches[0]]
            dataset_probe.append(f"test dataset __getitem__ start_frame={int(item['start_frame'])}, frame_indices_first_last={int(item['frame_indices'][0])}-{int(item['frame_indices'][-1])}")
    except Exception as exc:
        dataset_probe.append(f"test dataset probe failed: {exc}")
    try:
        train_ds = SAISELDSequenceDataset(cfg, "train", training=True, max_sequences=1)
        starts = [int(train_ds[0]["start_frame"]) for _ in range(5)]
        dataset_probe.append(f"train dataset random-crop sample starts over 5 reads={starts}")
    except Exception as exc:
        dataset_probe.append(f"train dataset probe failed: {exc}")

    lines = [
        "# Feature Dynamics Report",
        "",
        f"Sequence: `{record.split_dir}/{record.sequence}`",
        f"Audio source: `{audio_source}`",
        f"Visual cache: `{record.visual_cache_path}`",
        f"Frames inspected: {start} to {start + n - 1}",
        "",
        "## Shapes",
        "",
        f"- audio: {tuple(audio.shape)}",
        f"- visual heatmap: {tuple(visual.shape)}",
        f"- heatmap embedding: {tuple(visual_embedding.shape)}",
        f"- visual valid frames: {int(visual_mask.sum())}/{int(visual_mask.numel())}",
        "",
        "## Frame-To-Frame Differences",
        "",
        f"- audio L1: {summarize_arr(audio_l1)}",
        f"- audio L2: {summarize_arr(audio_l2)}",
        f"- visual heatmap L1: {summarize_arr(visual_l1)}",
        f"- visual heatmap L2: {summarize_arr(visual_l2)}",
        f"- heatmap embedding L1: {summarize_arr(embedding_l1)}",
        f"- heatmap embedding L2: {summarize_arr(embedding_l2)}",
        "",
        "## Alignment",
        "",
        f"- audio feature frames: {audio.shape[0]}",
        f"- visual feature frames loaded: {visual.shape[0]}",
        f"- visual embedding frames loaded: {visual_embedding.shape[0]}",
        f"- video info: `{video_info}`",
        "",
        "## Dataset Probe",
        "",
    ]
    lines.extend(f"- {item}" for item in dataset_probe)
    lines.extend(
        [
            "",
            "## Diagnosis Flags",
            "",
            f"- audio_features_static: {bool(audio_l1.size and float(audio_l1.mean()) <= 1e-8)}",
            f"- visual_heatmap_static_or_empty: {bool((visual_l1.size and float(visual_l1.mean()) <= 1e-8) or int(visual_mask.sum()) == 0)}",
            f"- heatmap_embedding_static: {bool(embedding_l1.size and float(embedding_l1.mean()) <= 1e-8)}",
            f"- feature_frame_counts_match_requested_window: {audio.shape[0] == visual.shape[0] == visual_embedding.shape[0] == n}",
            "",
            "## Artifacts",
            "",
            "- `audio_feature_diff.png`",
            "- `visual_feature_diff.png`",
            "",
        ]
    )
    report = out_dir / "feature_dynamics_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
