from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from av_seld.data.audio_features import wav_duration_seconds
from av_seld.data.labels import fast_max_frame_index, sequence_name_from_label
from av_seld.utils.config import load_config


def count_frames(out_dir: Path, sequence: str) -> tuple[int, bool]:
    files = sorted(out_dir.glob(f"{sequence}_*.png"))
    if not files:
        return 0, False
    return len(files), files[0].name.endswith("_0000.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_sequences", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    video_root = Path(cfg["video_root"])
    audio_root = Path(cfg["audio_root"])
    labels_root = Path(cfg["labels_root"])
    frames_root = Path(cfg["frames_root"])
    ffmpeg = cfg.get("ffmpeg") or shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg not found; set `ffmpeg` in config")
    rows = []
    label_files = sorted(labels_root.rglob("*.json"))
    train_allow = set(cfg.get("data", {}).get("sequence_allowlist_train", []) or [])
    test_allow = set(cfg.get("data", {}).get("sequence_allowlist_test", []) or [])
    if train_allow or test_allow:
        filtered = []
        for p in label_files:
            seq = sequence_name_from_label(p)
            if "train" in p.parent.name and train_allow and seq not in train_allow:
                continue
            if "test" in p.parent.name and test_allow and seq not in test_allow:
                continue
            filtered.append(p)
        label_files = filtered
    if args.max_sequences:
        label_files = label_files[: args.max_sequences]
    for label_path in label_files:
        split_dir = label_path.parent.name
        seq = sequence_name_from_label(label_path)
        video_path = video_root / split_dir / f"{seq}.mp4"
        audio_path = audio_root / split_dir / f"{seq}.wav"
        out_dir = frames_root / split_dir / seq
        frame_count, starts_zero = count_frames(out_dir, seq)
        wav_sec = wav_duration_seconds(audio_path) if audio_path.exists() else None
        expected = int(round(wav_sec * int(cfg.get("fps", 10)))) if wav_sec else None
        max_label = fast_max_frame_index(label_path)
        status = "missing_video" if not video_path.exists() else "ok"
        if frame_count > 0 and expected is not None and abs(frame_count - expected) <= 2 and starts_zero and not args.force:
            status = "skip_existing"
        rows.append(
            {
                "sequence": seq,
                "split_dir": split_dir,
                "video": str(video_path),
                "wav_duration_sec": wav_sec,
                "label_max_frame": max_label,
                "existing_frames": frame_count,
                "starts_at_0000": starts_zero,
                "expected_10fps_frames": expected,
                "status": status,
            }
        )
        if args.dry_run or status in {"skip_existing", "missing_video"}:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(ffmpeg),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "fps=10,scale=360:180",
            "-start_number",
            "0",
            str(out_dir / f"{seq}_%04d.png"),
        ]
        subprocess.run(cmd, check=True)
        rows[-1]["status"] = "extracted"
        new_count, new_zero = count_frames(out_dir, seq)
        rows[-1]["existing_frames"] = new_count
        rows[-1]["starts_at_0000"] = new_zero
    report_path = frames_root / "frame_index_alignment_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"frames_root": str(frames_root), "dry_run": args.dry_run, "sequences": rows}, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "num_sequences": len(rows), "dry_run": args.dry_run}, indent=2))


if __name__ == "__main__":
    main()
