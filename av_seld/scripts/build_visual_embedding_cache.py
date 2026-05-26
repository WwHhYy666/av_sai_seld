from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.data.video_features import find_visual_cache_file
from av_seld.utils.config import load_config


def build_embedding_item(source_file: Path) -> dict[str, Any]:
    obj = torch.load(source_file, map_location="cpu")
    embedding = obj.get("heatmap_embedding")
    if embedding is None:
        heatmaps = obj.get("heatmaps")
        if heatmaps is None:
            raise ValueError(f"{source_file} has neither heatmap_embedding nor heatmaps")
        heatmaps = heatmaps.float()
        flat = heatmaps.flatten(2)
        maxv = flat.max(dim=-1).values
        meanv = flat.mean(dim=-1)
        sumv = flat.sum(dim=-1) / float(heatmaps.shape[-2] * heatmaps.shape[-1])
        area = (flat > 0.05).float().mean(dim=-1)
        embedding = torch.stack([maxv, meanv, sumv, area], dim=-1).flatten(1)
    frame_indices = obj.get("frame_indices")
    if frame_indices is None:
        frame_indices = torch.arange(int(embedding.shape[0]), dtype=torch.long)
    return {
        "heatmap_embedding": embedding.half().contiguous(),
        "frame_indices": frame_indices.long().contiguous(),
        "sequence": obj.get("sequence"),
        "split_dir": obj.get("split_dir"),
        "meta": {
            **dict(obj.get("meta", {}) or {}),
            "cache_type": "heatmap_embedding_only",
            "source_cache": str(source_file),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--source_root", default=None)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    source_root = Path(args.source_root or cfg.get("data", {}).get("visual_cache_root") or cfg.get("visual_cache_root") or "data/visual_cache").expanduser()
    output_root = Path(args.output_root).expanduser()
    cfg.setdefault("data", {})["visual_cache_root"] = str(source_root)
    cfg["visual_cache_root"] = str(source_root)
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    excluded = load_exclusion_list(cfg)
    splits = ["train", "test"] if args.split == "all" else [args.split]
    manifest: dict[str, Any] = {
        "source_root": str(source_root),
        "output_root": str(output_root),
        "config": args.config,
        "cache_type": "heatmap_embedding_only",
        "num_sequences": 0,
        "num_built": 0,
        "num_skipped": 0,
        "num_missing_source": 0,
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
            source_file = find_visual_cache_file(source_root, rec.split_dir, rec.sequence)
            out = output_root / rec.split_dir / f"{rec.sequence}.pt"
            item = {
                "sequence": rec.sequence,
                "split_dir": rec.split_dir,
                "source": str(source_file) if source_file else None,
                "path": str(out),
                "status": "pending",
            }
            if source_file is None:
                item["status"] = "missing_source"
                manifest["num_missing_source"] += 1
                manifest["files"].append(item)
                print(f"missing {key}")
                continue
            if out.exists() and not args.force:
                item["status"] = "skipped_current"
                manifest["num_skipped"] += 1
                manifest["files"].append(item)
                print(f"skip {out}")
                continue
            try:
                built = build_embedding_item(source_file)
                built["sequence"] = rec.sequence
                built["split_dir"] = rec.split_dir
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(built, out)
                item["status"] = "built"
                item["embedding_shape"] = list(built["heatmap_embedding"].shape)
                item["bytes"] = out.stat().st_size
                manifest["num_built"] += 1
                print(out)
            except Exception as exc:
                item["status"] = "failed"
                item["error"] = repr(exc)
                manifest["num_failed"] += 1
                print(f"failed {key}: {exc}")
            manifest["files"].append(item)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
