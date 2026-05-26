from __future__ import annotations

import argparse
import json
from pathlib import Path

from av_seld.data.dataset import discover_sequences, scan_sequence_inventory, write_missing_video_exclusion_files
from av_seld.data.video_features import detect_visual_cache_root, inspect_npz
from av_seld.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_sequences", type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["project_root"])
    labels_root = Path(cfg["labels_root"])
    frames_root = Path(cfg["frames_root"])
    visual_root = detect_visual_cache_root(cfg)
    inventory = scan_sequence_inventory(cfg)
    write_missing_video_exclusion_files(cfg, inventory)
    train_all, train_excluded = discover_sequences(cfg, "train", return_excluded=True)
    test_all, test_excluded = discover_sequences(cfg, "test", return_excluded=True)
    train = train_all[: args.max_sequences]
    test = test_all[: args.max_sequences]
    report = {
        "project_root": str(root),
        **inventory,
        "require_video": bool(cfg.get("data", {}).get("require_video", False)),
        "require_visual_cache": bool(cfg.get("data", {}).get("require_visual_cache", False)),
        "labels_root": str(labels_root),
        "frames_root": str(frames_root),
        "frames_root_exists": frames_root.exists(),
        "visual_cache_root": str(visual_root) if visual_root else None,
        "effective_train_sequences": len(train_all),
        "effective_test_sequences": len(test_all),
        "effective_split_counts": {
            "train": len(train_all),
            "test": len(test_all),
        },
        "excluded_split_counts": {
            "train": len(train_excluded),
            "test": len(test_excluded),
        },
        "train_excluded": [e.__dict__ for e in train_excluded],
        "test_excluded": [e.__dict__ for e in test_excluded],
        "num_train_sequences_sampled": len(train),
        "num_test_sequences_sampled": len(test),
        "train_excluded_sample": [e.__dict__ for e in train_excluded[: args.max_sequences]],
        "test_excluded_sample": [e.__dict__ for e in test_excluded[: args.max_sequences]],
        "train_sample": [r.__dict__ | {"label_path": str(r.label_path), "audio_path": str(r.audio_path), "video_path": str(r.video_path) if r.video_path else None, "visual_cache_path": str(r.visual_cache_path) if r.visual_cache_path else None} for r in train[: args.max_sequences]],
        "test_sample": [r.__dict__ | {"label_path": str(r.label_path), "audio_path": str(r.audio_path), "video_path": str(r.video_path) if r.video_path else None, "visual_cache_path": str(r.visual_cache_path) if r.visual_cache_path else None} for r in test[: args.max_sequences]],
        "visual_cache_sample": None,
    }
    if visual_root:
        files = sorted(visual_root.rglob("*.npz"))
        if files:
            report["visual_cache_sample"] = inspect_npz(files[0])
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "dataset_inspection.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
