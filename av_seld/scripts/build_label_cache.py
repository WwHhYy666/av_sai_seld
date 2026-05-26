from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.data.labels import load_label_sequence, save_sparse_label_cache, sparse_label_cache_path
from av_seld.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_root", default=None)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})
    max_points = int(data_cfg.get("max_label_points_per_instance", 96))
    output_root = Path(args.output_root or data_cfg.get("label_cache_root") or Path(cfg["project_root"]) / "data" / "label_cache_sparse").expanduser()
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    excluded = load_exclusion_list(cfg)
    splits = ["train", "test"] if args.split == "all" else [args.split]
    manifest: dict[str, Any] = {
        "output_root": str(output_root),
        "config": args.config,
        "cache_type": "sparse_label_sequence",
        "max_points_per_instance": max_points,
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
            manifest["num_sequences"] += 1
            out = sparse_label_cache_path(output_root, rec.split_dir, rec.sequence, max_points)
            item = {
                "sequence": rec.sequence,
                "split_dir": rec.split_dir,
                "label_path": str(rec.label_path),
                "path": str(out),
                "status": "pending",
            }
            if out.exists() and not args.force:
                item["status"] = "skipped_current"
                item["bytes"] = out.stat().st_size
                manifest["num_skipped"] += 1
                manifest["files"].append(item)
                print(f"skip {out}")
                continue
            try:
                start = time.time()
                seq = load_label_sequence(rec.label_path, max_points)
                save_sparse_label_cache(seq, out, max_points)
                item["status"] = "built"
                item["seconds"] = round(time.time() - start, 3)
                item["frames"] = int(seq.max_frame_index + 1)
                item["num_instances"] = int(sum(len(v) for v in seq.instances_by_frame.values()))
                item["bytes"] = out.stat().st_size
                manifest["num_built"] += 1
                print(f"{out} {item['seconds']}s")
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = repr(exc)
                manifest["num_failed"] += 1
                print(f"failed {key}: {exc}")
            manifest["files"].append(item)
            output_root.mkdir(parents=True, exist_ok=True)
            (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
