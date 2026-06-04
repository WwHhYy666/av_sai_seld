from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.data.video_features import find_visual_cache_file
from av_seld.utils.config import load_config


def _safe_npz_value(data: np.lib.npyio.NpzFile, key: str, default: Any = None) -> Any:
    if key not in data:
        return default
    arr = data[key]
    if arr.shape == ():
        return arr.item()
    return arr.tolist()


def _weighted_stats(heatmaps: np.ndarray) -> np.ndarray:
    """Return [T,C,8] stats: max, mean, sum, area, peak_x, peak_y, centroid_x, centroid_y."""
    t, c, h, w = heatmaps.shape
    hm = np.nan_to_num(heatmaps.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    flat = hm.reshape(t, c, -1)
    maxv = flat.max(axis=-1)
    meanv = flat.mean(axis=-1)
    sumv = flat.sum(axis=-1) / float(h * w)
    area = (flat > 0.05).mean(axis=-1)
    peak_idx = flat.argmax(axis=-1)
    peak_y = (peak_idx // w).astype(np.float32) / max(1, h - 1)
    peak_x = (peak_idx % w).astype(np.float32) / max(1, w - 1)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(1, 1, h, 1)
    xs = ((np.arange(w, dtype=np.float32) + 0.5) / float(w)).reshape(1, 1, 1, w)
    denom = hm.sum(axis=(2, 3)).clip(min=1e-6)
    theta = xs * (2.0 * np.pi)
    sin_x = (hm * np.sin(theta)).sum(axis=(2, 3)) / denom
    cos_x = (hm * np.cos(theta)).sum(axis=(2, 3)) / denom
    cx = np.arctan2(sin_x, cos_x)
    cx = np.where(cx < 0, cx + 2.0 * np.pi, cx) / (2.0 * np.pi)
    cy = (hm * ys).sum(axis=(2, 3)) / denom
    stats = np.stack([maxv, meanv, sumv, area, peak_x, peak_y, cx, cy], axis=-1)
    return stats.astype(np.float32)


def heatmap_embedding(heatmaps: np.ndarray) -> np.ndarray:
    stats = _weighted_stats(heatmaps)
    # Keep spatial information: confidence, area, peak, and circular centroid.
    return stats.reshape(stats.shape[0], -1).astype(np.float32)


def heatmap_pose_tokens(heatmaps: np.ndarray, channel_names: list[str], max_pose_tokens: int, token_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stats = _weighted_stats(heatmaps)
    pose_indices = [i for i, name in enumerate(channel_names) if "_pose_" in name]
    if not pose_indices:
        pose_indices = list(range(min(heatmaps.shape[1], max_pose_tokens)))
    pose_indices = pose_indices[:max_pose_tokens]
    t = heatmaps.shape[0]
    tokens = np.zeros((t, max_pose_tokens, token_dim), dtype=np.float32)
    mask = np.zeros((t, max_pose_tokens), dtype=bool)
    conf = np.zeros((t, max_pose_tokens), dtype=np.float32)
    for j, ch in enumerate(pose_indices):
        ch_stats = stats[:, ch]
        maxv = ch_stats[:, 0]
        tokens[:, j, 0] = 1.0
        tokens[:, j, 1] = maxv
        tokens[:, j, 2] = float(ch) / max(1, heatmaps.shape[1] - 1)
        tokens[:, j, 3] = ch_stats[:, 4]
        tokens[:, j, 4] = ch_stats[:, 5]
        tokens[:, j, 5] = ch_stats[:, 6]
        tokens[:, j, 6] = ch_stats[:, 7]
        tokens[:, j, 7] = ch_stats[:, 3]
        tokens[:, j, 8] = ch_stats[:, 1]
        tokens[:, j, 9] = ch_stats[:, 2]
        tokens[:, j, 10] = 1.0
        tokens[:, j, 11] = (maxv > 0.01).astype(np.float32)
        mask[:, j] = maxv > 0.01
        conf[:, j] = maxv
    return tokens, mask, conf


def object_tokens_from_raw(data: np.lib.npyio.NpzFile, t: int, max_object_tokens: int, token_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    required = {"raw_label_ids", "raw_scores", "raw_bboxes_xyxy_norm"}
    if not required.issubset(set(data.files)):
        return None
    label_ids = np.asarray(data["raw_label_ids"], dtype=np.float32)[:t]
    scores = np.asarray(data["raw_scores"], dtype=np.float32)[:t]
    bboxes = np.asarray(data["raw_bboxes_xyxy_norm"], dtype=np.float32)[:t]
    n = min(label_ids.shape[1], scores.shape[1], bboxes.shape[1])
    tokens = np.zeros((t, max_object_tokens, token_dim), dtype=np.float32)
    mask = np.zeros((t, max_object_tokens), dtype=bool)
    conf = np.zeros((t, max_object_tokens), dtype=np.float32)
    for ti in range(t):
        valid = np.where((label_ids[ti, :n] >= 0) & (scores[ti, :n] > 0))[0]
        if valid.size == 0:
            continue
        order = valid[np.argsort(-scores[ti, valid])[:max_object_tokens]]
        for j, idx in enumerate(order):
            x1, y1, x2, y2 = np.clip(bboxes[ti, idx], 0.0, 1.0)
            w = max(0.0, float(x2 - x1))
            h = max(0.0, float(y2 - y1))
            tokens[ti, j, 0] = 0.0
            tokens[ti, j, 1] = float(scores[ti, idx])
            tokens[ti, j, 2] = float(label_ids[ti, idx]) / 12.0
            tokens[ti, j, 3:7] = [x1, y1, x2, y2]
            tokens[ti, j, 7] = (x1 + x2) * 0.5
            tokens[ti, j, 8] = (y1 + y2) * 0.5
            tokens[ti, j, 9] = w
            tokens[ti, j, 10] = h
            tokens[ti, j, 11] = 1.0
            mask[ti, j] = True
            conf[ti, j] = float(scores[ti, idx])
    return tokens, mask, conf


def object_tokens_from_heatmap(heatmaps: np.ndarray, channel_names: list[str], max_object_tokens: int, token_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stats = _weighted_stats(heatmaps)
    object_indices = [i for i, name in enumerate(channel_names) if "_pose_" not in name]
    object_indices = object_indices[:max_object_tokens]
    t = heatmaps.shape[0]
    tokens = np.zeros((t, max_object_tokens, token_dim), dtype=np.float32)
    mask = np.zeros((t, max_object_tokens), dtype=bool)
    conf = np.zeros((t, max_object_tokens), dtype=np.float32)
    for j, ch in enumerate(object_indices):
        ch_stats = stats[:, ch]
        maxv = ch_stats[:, 0]
        tokens[:, j, 0] = 0.0
        tokens[:, j, 1] = maxv
        tokens[:, j, 2] = float(ch) / max(1, heatmaps.shape[1] - 1)
        tokens[:, j, 3] = ch_stats[:, 4]
        tokens[:, j, 4] = ch_stats[:, 5]
        tokens[:, j, 5] = ch_stats[:, 6]
        tokens[:, j, 6] = ch_stats[:, 7]
        tokens[:, j, 7] = ch_stats[:, 3]
        tokens[:, j, 8] = ch_stats[:, 1]
        tokens[:, j, 9] = ch_stats[:, 2]
        tokens[:, j, 10] = 0.0
        tokens[:, j, 11] = (maxv > 0.01).astype(np.float32)
        mask[:, j] = maxv > 0.01
        conf[:, j] = maxv
    return tokens, mask, conf


def build_one(data: np.lib.npyio.NpzFile, cfg: dict) -> dict[str, Any]:
    visual_cfg = cfg.get("visual", {})
    heatmaps = np.asarray(data["heatmaps"], dtype=np.float32)
    if heatmaps.ndim != 4:
        raise ValueError(f"heatmaps must be [T,C,H,W], got {heatmaps.shape}")
    channel_names = [str(v) for v in _safe_npz_value(data, "channel_names", [])]
    if not channel_names:
        channel_names = [f"ch{i}" for i in range(heatmaps.shape[1])]
    token_dim = int(visual_cfg.get("structured_token_dim", 12))
    max_object_tokens = int(visual_cfg.get("max_object_tokens", 8))
    max_pose_tokens = int(visual_cfg.get("max_pose_tokens", 18))
    t = heatmaps.shape[0]
    obj = object_tokens_from_raw(data, t, max_object_tokens, token_dim)
    if obj is None:
        obj = object_tokens_from_heatmap(heatmaps, channel_names, max_object_tokens, token_dim)
    pose = heatmap_pose_tokens(heatmaps, channel_names, max_pose_tokens, token_dim)
    visual_tokens = np.concatenate([obj[0], pose[0]], axis=1)
    visual_token_mask = np.concatenate([obj[1], pose[1]], axis=1)
    visual_token_conf = np.concatenate([obj[2], pose[2]], axis=1)
    raw_available = {
        "dino": any("embedding" in k.lower() and "heatmap" not in k.lower() for k in data.files),
        "rtmpose": "raw_keypoints_xy_norm" in data,
        "bbox": "raw_bboxes_xyxy_norm" in data,
        "keypoint": "raw_keypoints_xy_norm" in data,
    }
    return {
        "heatmaps": torch.from_numpy(heatmaps).half(),
        "heatmap_embedding": torch.from_numpy(heatmap_embedding(heatmaps)).half(),
        "visual_tokens": torch.from_numpy(visual_tokens).half(),
        "visual_token_mask": torch.from_numpy(visual_token_mask),
        "visual_token_confidence": torch.from_numpy(visual_token_conf).half(),
        "frame_indices": torch.arange(t, dtype=torch.long),
        "raw_available": raw_available,
        "meta": {
            "fps": float(_safe_npz_value(data, "fps", cfg.get("fps", 10))),
            "channel_names": channel_names,
            "occupancy_channel_names": _safe_npz_value(data, "occupancy_channel_names", []),
            "pose_channel_names": _safe_npz_value(data, "pose_channel_names", []),
            "raw_label_names": _safe_npz_value(data, "raw_label_names", []),
            "keypoint_names": _safe_npz_value(data, "keypoint_names", []),
            "heatmap_shape": list(heatmaps.shape),
            "structured_token_dim": token_dim,
            "max_object_tokens": max_object_tokens,
            "max_pose_tokens": max_pose_tokens,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--source_cache", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    source = Path(args.source_cache).expanduser()
    output_root = Path(args.output_root).expanduser()
    cfg.setdefault("data", {})["visual_cache_root"] = str(source)
    cfg["visual_cache_root"] = str(source)
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    excluded = load_exclusion_list(cfg)
    splits = ["train", "test"] if args.split == "all" else [args.split]
    manifest: dict[str, Any] = {
        "source_cache": str(source),
        "output_root": str(output_root),
        "config": args.config,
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
            source_file = find_visual_cache_file(source, rec.split_dir, rec.sequence)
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
                item["status"] = "skipped_existing"
                manifest["num_skipped"] += 1
                manifest["files"].append(item)
                print(f"skip {out}")
                continue
            try:
                if source_file.suffix != ".npz":
                    raise ValueError(f"expected .npz source cache, got {source_file}")
                data = np.load(source_file, allow_pickle=True)
                built = build_one(data, cfg)
                built.update(
                    {
                        "sequence": rec.sequence,
                        "split_dir": rec.split_dir,
                        "has_video": rec.video_path is not None,
                        "has_visual_cache": True,
                    }
                )
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save(built, out)
                item["status"] = "built"
                item["heatmap_shape"] = list(built["heatmaps"].shape)
                item["heatmap_embedding_shape"] = list(built["heatmap_embedding"].shape)
                item["visual_tokens_shape"] = list(built["visual_tokens"].shape)
                item["raw_available"] = built["raw_available"]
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

    docs = Path(cfg["project_root"]) / "docs"
    docs.mkdir(exist_ok=True)
    sample_built = next((f for f in manifest["files"] if f["status"] in {"built", "skipped_existing"}), None)
    lines = [
        "# Visual Cache Build Report",
        "",
        f"Source: `{source}`",
        f"Output root: `{output_root}`",
        "",
        f"Sequences considered: {manifest['num_sequences']}",
        f"Built: {manifest['num_built']}",
        f"Skipped existing: {manifest['num_skipped']}",
        f"Missing source: {manifest['num_missing_source']}",
        f"Failed: {manifest['num_failed']}",
        "",
        "The builder keeps the original 24-channel heatmap and derives compact structured tokens from real cache contents. It does not fabricate raw DINO embeddings when they are absent.",
        "",
        "Generated tensors per sequence:",
        "",
        "- `heatmaps`: `[T, 24, 9, 36]`",
        "- `heatmap_embedding`: `[T, C*8]` from per-channel confidence, area, peak, and circular centroid statistics.",
        "- `visual_tokens`: `[T, max_object_tokens + max_pose_tokens, 12]`.",
        "- `visual_token_mask` and `visual_token_confidence`: same token timeline.",
        "- `frame_indices`: `[T]`, 0-based, 10 FPS.",
        "",
    ]
    if sample_built:
        lines.extend(["## Sample", "", f"`{sample_built['path']}`", ""])
        for key in ("heatmap_shape", "heatmap_embedding_shape", "visual_tokens_shape", "raw_available"):
            if key in sample_built:
                lines.append(f"- `{key}`: `{sample_built[key]}`")
    (docs / "visual_cache_build_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
