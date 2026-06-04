from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from av_seld.data.audio_features import extract_features_for_segment
from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.utils.config import load_config


def audio_params(cfg: dict) -> dict:
    audio_cfg = cfg.get("audio", {})
    return {
        "sample_rate": int(cfg.get("sample_rate", 24000)),
        "fps": int(cfg.get("fps", 10)),
        "n_fft": int(audio_cfg.get("n_fft", 512)),
        "hop_length": int(audio_cfg.get("hop_length", 240)),
        "win_length": int(audio_cfg.get("win_length", 512)),
        "n_mels": int(audio_cfg.get("n_mels", 64)),
        "gcc_max_lag": int(audio_cfg.get("gcc_max_lag", 8)),
        "feature_channels": int(audio_cfg.get("in_channels", 22)),
        "feature_type": "logmag_ipd_signed_gccphat_v3",
        "time_aggregation": "adaptive_pool_v3",
    }


def cache_is_current(path: Path, params: dict, frames: int) -> bool:
    if not path.exists():
        return False
    try:
        obj = torch.load(path, map_location="cpu")
    except Exception:
        return False
    feat = obj.get("features") if isinstance(obj, dict) else obj
    if feat is None or int(feat.shape[0]) < int(frames):
        return False
    return dict(obj.get("params", {})) == params if isinstance(obj, dict) else False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    splits = ["train", "test"] if args.split == "all" else [args.split]
    root = Path(args.output_root or cfg.get("data", {}).get("audio_cache_root", cfg["audio_cache_root"])).expanduser()
    fps = int(cfg.get("fps", 10))
    params = audio_params(cfg)
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    excluded = load_exclusion_list(cfg)
    manifest = {
        "root": str(root),
        "config": args.config,
        "params": params,
        "split": args.split,
        "num_sequences": 0,
        "num_built": 0,
        "num_skipped": 0,
        "num_failed": 0,
        "excluded_missing_video_sequences": sorted(excluded),
        "files": [],
    }
    for split in splits:
        records = discover_sequences(cfg, split, max_sequences=args.max_sequences)
        for rec in records:
            key = sequence_key(rec.split_dir, rec.sequence)
            if key in excluded:
                continue
            frames = max(rec.max_label_frame + 1, int(round(rec.duration_sec * fps)))
            out = root / rec.split_dir / f"{rec.sequence}.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            manifest["num_sequences"] += 1
            item = {
                "sequence": rec.sequence,
                "split_dir": rec.split_dir,
                "path": str(out),
                "duration_sec": rec.duration_sec,
                "num_frames": frames,
                "status": "pending",
            }
            if not args.force and cache_is_current(out, params, frames):
                item["status"] = "skipped_current"
                manifest["num_skipped"] += 1
                manifest["files"].append(item)
                print(f"skip {out}")
                continue
            try:
                feat = extract_features_for_segment(rec.audio_path, 0, frames, cfg)
                torch.save(
                    {
                        "features": feat.half(),
                        "fps": fps,
                        "sequence": rec.sequence,
                        "split_dir": rec.split_dir,
                        "duration_sec": rec.duration_sec,
                        "num_frames": int(feat.shape[0]),
                        "feature_shape": list(feat.shape),
                        "params": params,
                    },
                    out,
                )
                item["status"] = "built"
                item["feature_shape"] = list(feat.shape)
                manifest["num_built"] += 1
                print(out)
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = repr(exc)
                manifest["num_failed"] += 1
                print(f"failed {rec.split_dir}/{rec.sequence}: {exc}")
            manifest["files"].append(item)
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    docs = Path(cfg["project_root"]) / "docs"
    docs.mkdir(exist_ok=True)
    lines = [
        "# Audio Cache Build Report",
        "",
        f"Root: `{root}`",
        "",
        f"Sequences considered: {manifest['num_sequences']}",
        f"Built: {manifest['num_built']}",
        f"Skipped current: {manifest['num_skipped']}",
        f"Failed: {manifest['num_failed']}",
        "",
        "## Parameters",
        "",
    ]
    lines.extend(f"- `{k}`: `{v}`" for k, v in params.items())
    lines.extend(["", "## Notes", "", "Features are `[T, n_mels, 22]` and contain log magnitude, IPD cosine/sine, and signed GCC-PHAT TDOA features aligned to 10 FPS with full-timeline adaptive pooling."])
    (docs / "audio_cache_build_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
