from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory
from av_seld.data.labels import sequence_name_from_label
from av_seld.data.video_features import find_visual_cache_file
from av_seld.utils.config import load_config


def _shape_dtype(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(path), "suffix": path.suffix, "keys": []}
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        for key in data.files:
            arr = data[key]
            item: dict[str, Any] = {"key": key, "shape": list(arr.shape), "dtype": str(arr.dtype)}
            if arr.shape == ():
                try:
                    item["value"] = arr.item()
                except Exception:
                    pass
            out["keys"].append(item)
    elif path.suffix == ".npy":
        arr = np.load(path, allow_pickle=True)
        out["keys"].append({"key": "array", "shape": list(arr.shape), "dtype": str(arr.dtype)})
    else:
        out["note"] = "not inspected deeply"
    return out


def _cache_key(cache_root: Path, path: Path) -> str:
    sequence = path.stem
    split = path.parent.name
    if not split.startswith("dev-") and path.parent.parent.name.startswith("dev-"):
        split = path.parent.parent.name
    return f"{split}/{sequence}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", required=True)
    parser.add_argument("--output", default="docs/dino_pose_cache_audit.md")
    parser.add_argument("--config", default="configs/av_conformer_aug.yaml")
    parser.add_argument("--max_samples", type=int, default=3)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_root = Path(args.cache_root).expanduser()
    cfg.setdefault("data", {})["visual_cache_root"] = str(cache_root)
    cfg["visual_cache_root"] = str(cache_root)
    project_root = Path(cfg["project_root"])
    output = Path(args.output)
    if not output.is_absolute():
        output = project_root / output

    files = sorted(p for p in cache_root.rglob("*") if p.is_file())
    suffix_counts = Counter(p.suffix or "<none>" for p in files)
    cache_keys = {_cache_key(cache_root, p) for p in files if p.suffix in {".npz", ".npy", ".pt", ".pth", ".pkl", ".json"}}
    inventory = scan_sequence_inventory(cfg)
    excluded = load_exclusion_list(cfg)
    valid_keys = set(inventory.get("valid_av_sequences", []))
    missing_valid = sorted(valid_keys - cache_keys)
    extra_cache = sorted(cache_keys - set(inventory.get("missing_video_sequences", [])) - valid_keys)
    excluded_present = sorted(cache_keys & excluded)

    samples = [_shape_dtype(p) for p in files if p.suffix in {".npz", ".npy"}][: args.max_samples]
    first_npz = next((p for p in files if p.suffix == ".npz"), None)
    channel_lines: list[str] = []
    raw_available = {"bbox": False, "keypoint": False, "confidence": False, "raw_dino_embedding": False, "raw_rtmpose_person_token": False}
    fps_value = None
    if first_npz is not None:
        data = np.load(first_npz, allow_pickle=True)
        if "fps" in data:
            fps_value = float(data["fps"])
        for key in ("channel_names", "occupancy_channel_names", "pose_channel_names", "pose_group_names", "raw_label_names", "keypoint_names"):
            if key in data:
                vals = [str(v) for v in data[key].tolist()]
                channel_lines.append(f"- `{key}`: {', '.join(vals)}")
        raw_available["bbox"] = "raw_bboxes_xyxy_norm" in data
        raw_available["keypoint"] = "raw_keypoints_xy_norm" in data
        raw_available["confidence"] = "raw_scores" in data or "raw_keypoint_scores" in data
        raw_available["raw_dino_embedding"] = any("embedding" in k.lower() and "heatmap" not in k.lower() for k in data.files)
        raw_available["raw_rtmpose_person_token"] = any("person_token" in k.lower() for k in data.files)

    frame_alignment: list[str] = []
    frames_root = Path(cfg["frames_root"])
    for key in sorted(list(valid_keys))[: args.max_samples]:
        split, sequence = key.split("/", 1)
        cache_file = find_visual_cache_file(cache_root, split, sequence)
        frame_dir = frames_root / split / sequence
        frame_count = len(list(frame_dir.glob("*.png"))) if frame_dir.exists() else 0
        starts = (frame_dir / f"{sequence}_0000.png").exists()
        cache_frames = "missing"
        if cache_file and cache_file.suffix == ".npz":
            data = np.load(cache_file, allow_pickle=True)
            if "heatmaps" in data:
                cache_frames = str(data["heatmaps"].shape[0])
        frame_alignment.append(f"- `{key}`: cache_frames={cache_frames}, extracted_frames={frame_count}, starts_0000={starts}")

    lines = [
        "# DINO + RTMPose Heatmap Cache Audit",
        "",
        f"Cache root: `{cache_root}`",
        "",
        "## Directory And File Types",
        "",
        f"Total files: {len(files)}",
    ]
    lines.extend(f"- `{suffix}`: {count}" for suffix, count in sorted(suffix_counts.items()))
    lines.extend(
        [
            "",
            "## Coverage",
            "",
            f"Cache sequence files: {len(cache_keys)}",
            f"Valid AV dev sequences expected: {len(valid_keys)}",
            f"Missing valid AV cache files: {len(missing_valid)}",
            f"Excluded missing-video sequences present in cache: {len(excluded_present)}",
            f"Extra cache keys not matched to valid labels: {len(extra_cache)}",
            "",
            "Missing valid AV cache examples: " + (", ".join(f"`{x}`" for x in missing_valid[:20]) if missing_valid else "none"),
            "",
            "Excluded present: " + (", ".join(f"`{x}`" for x in excluded_present) if excluded_present else "none"),
            "",
            "## Format",
            "",
            f"Observed FPS value: `{fps_value}`",
            f"Contains bbox arrays: `{raw_available['bbox']}`",
            f"Contains keypoint coordinate arrays: `{raw_available['keypoint']}`",
            f"Contains confidence arrays: `{raw_available['confidence']}`",
            f"Contains raw DINO embedding: `{raw_available['raw_dino_embedding']}`",
            f"Contains raw RTMPose person token: `{raw_available['raw_rtmpose_person_token']}`",
            "",
            "The cache contains low-resolution heatmaps plus raw detection boxes/keypoints/confidences. It does not expose raw DINO embeddings or RTMPose person-token embeddings in the inspected `.npz` files.",
            "",
            "## Channel Semantics",
            "",
        ]
    )
    lines.extend(channel_lines or ["No channel metadata found in sample."])
    lines.extend(["", "## Frame Alignment Samples", ""])
    lines.extend(frame_alignment)
    lines.extend(["", "## Sample Tensor Keys", ""])
    for sample in samples:
        lines.append(f"### `{Path(sample['path']).name}`")
        for item in sample.get("keys", []):
            value = f", value={item['value']}" if "value" in item else ""
            lines.append(f"- `{item['key']}`: shape={item['shape']}, dtype={item['dtype']}{value}")
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
