from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOGGER = logging.getLogger("av_seld")


def detect_visual_cache_root(cfg: dict[str, Any]) -> Path | None:
    data_root = cfg.get("data", {}).get("visual_cache_root")
    if data_root:
        p = Path(data_root).expanduser()
        if p.exists():
            return p
    root = cfg.get("visual_cache_root")
    if root:
        p = Path(root).expanduser()
        if p.exists():
            return p
    for candidate in cfg.get("visual", {}).get("cache_candidates", []):
        p = Path(candidate).expanduser()
        if p.exists():
            return p
    return None


def find_visual_cache_file(cache_root: Path | None, split_dir: str, sequence: str) -> Path | None:
    if cache_root is None:
        return None
    candidates = [
        cache_root / split_dir / f"{sequence}.pt",
        cache_root / f"{sequence}.pt",
        cache_root / split_dir / f"{sequence}.npz",
        cache_root / "video_dev" / split_dir / f"{sequence}.npz",
        cache_root / f"{sequence}.npz",
        cache_root / split_dir / f"{sequence}.npy",
        cache_root / f"{sequence}.npy",
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = list(cache_root.rglob(f"{sequence}.pt")) + list(cache_root.rglob(f"{sequence}.npz")) + list(cache_root.rglob(f"{sequence}.npy"))
    return matches[0] if matches else None


def _empty_visual(num_frames: int, expected_channels: int, token_count: int = 0, token_dim: int = 12, embedding_dim: int = 0) -> dict[str, torch.Tensor]:
    return {
        "visual": torch.zeros(num_frames, expected_channels, 9, 36),
        "visual_mask": torch.zeros(num_frames, dtype=torch.bool),
        "visual_tokens": torch.zeros(num_frames, token_count, token_dim),
        "visual_token_mask": torch.zeros(num_frames, token_count, dtype=torch.bool),
        "visual_token_confidence": torch.zeros(num_frames, token_count),
        "heatmap_embedding": torch.zeros(num_frames, embedding_dim),
    }


def _pad_time(x: torch.Tensor, start_frame: int, num_frames: int, fill: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    end = start_frame + num_frames
    chunk = x[start_frame:end]
    valid = torch.zeros(num_frames, dtype=torch.bool)
    if chunk.shape[0] > 0:
        valid[: chunk.shape[0]] = True
    if chunk.shape[0] < num_frames:
        pad_shape = (num_frames - chunk.shape[0], *x.shape[1:])
        pad = torch.full(pad_shape, fill, dtype=x.dtype)
        chunk = torch.cat([chunk, pad], dim=0)
    return chunk.contiguous(), valid


def load_visual_cache_segment(
    cache_file: Path | None,
    start_frame: int,
    num_frames: int,
    expected_channels: int = 24,
    visual_cfg: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Load visual cache as heatmaps plus optional structured visual tokens."""
    visual_cfg = visual_cfg or {}
    token_dim = int(visual_cfg.get("structured_token_dim", 12))
    max_object_tokens = int(visual_cfg.get("max_object_tokens", 8))
    max_pose_tokens = int(visual_cfg.get("max_pose_tokens", 18))
    use_object_tokens = bool(visual_cfg.get("use_object_tokens", True))
    use_pose_tokens = bool(visual_cfg.get("use_pose_tokens", True))
    visual_mode = str(visual_cfg.get("visual_mode", "structured_tokens"))
    token_count = (max_object_tokens if use_object_tokens else 0) + (max_pose_tokens if use_pose_tokens else 0)
    embedding_dim = int(visual_cfg.get("heatmap_embedding_dim", expected_channels * 4))
    if cache_file is None or not cache_file.exists():
        return _empty_visual(num_frames, expected_channels, token_count, token_dim, embedding_dim)
    if cache_file.suffix == ".pt":
        obj = torch.load(cache_file, map_location="cpu")
        heatmaps = obj.get("heatmaps")
        if heatmaps is None:
            heatmaps = obj.get("visual")
        embedding = obj.get("heatmap_embedding")
        if heatmaps is None and embedding is not None:
            embedding = embedding.float()
            if embedding.shape[-1] < embedding_dim:
                embedding = torch.cat([embedding, torch.zeros(embedding.shape[0], embedding_dim - embedding.shape[-1])], dim=-1)
            embedding = embedding[:, :embedding_dim]
            embedding, valid = _pad_time(embedding, start_frame, num_frames)
            out = _empty_visual(num_frames, expected_channels, token_count, token_dim, embedding_dim)
            out["visual_mask"] = valid
            out["heatmap_embedding"] = embedding.contiguous()
            return out
        if heatmaps is None:
            LOGGER.warning("Structured visual cache %s has no heatmaps; using zeros", cache_file)
            return _empty_visual(num_frames, expected_channels, token_count, token_dim, embedding_dim)
        heatmaps = heatmaps.float()
        visual, valid = _pad_time(heatmaps, start_frame, num_frames)
        if visual.shape[1] < expected_channels:
            pad = torch.zeros(visual.shape[0], expected_channels - visual.shape[1], visual.shape[2], visual.shape[3])
            visual = torch.cat([visual, pad], dim=1)
        visual = visual[:, :expected_channels].contiguous()

        all_tokens = obj.get("visual_tokens")
        all_mask = obj.get("visual_token_mask")
        all_conf = obj.get("visual_token_confidence")
        if all_tokens is None:
            all_tokens = torch.zeros(heatmaps.shape[0], token_count, token_dim)
            all_mask = torch.zeros(heatmaps.shape[0], token_count, dtype=torch.bool)
            all_conf = torch.zeros(heatmaps.shape[0], token_count)
        all_tokens = all_tokens.float()
        all_mask = all_mask.bool() if all_mask is not None else torch.ones(all_tokens.shape[:2], dtype=torch.bool)
        all_conf = all_conf.float() if all_conf is not None else all_tokens[..., 1].clamp_min(0.0)
        source_obj = int(obj.get("meta", {}).get("max_object_tokens", max_object_tokens))
        source_pose = int(obj.get("meta", {}).get("max_pose_tokens", max_pose_tokens))
        parts_tokens: list[torch.Tensor] = []
        parts_mask: list[torch.Tensor] = []
        parts_conf: list[torch.Tensor] = []
        if use_object_tokens and source_obj > 0:
            n = min(max_object_tokens, source_obj)
            parts_tokens.append(all_tokens[:, :n])
            parts_mask.append(all_mask[:, :n])
            parts_conf.append(all_conf[:, :n])
        if use_pose_tokens and source_pose > 0:
            pose_start = source_obj
            n = min(max_pose_tokens, source_pose)
            parts_tokens.append(all_tokens[:, pose_start : pose_start + n])
            parts_mask.append(all_mask[:, pose_start : pose_start + n])
            parts_conf.append(all_conf[:, pose_start : pose_start + n])
        if parts_tokens:
            tokens = torch.cat(parts_tokens, dim=1)
            token_mask = torch.cat(parts_mask, dim=1)
            token_conf = torch.cat(parts_conf, dim=1)
        else:
            tokens = torch.zeros(heatmaps.shape[0], 0, token_dim)
            token_mask = torch.zeros(heatmaps.shape[0], 0, dtype=torch.bool)
            token_conf = torch.zeros(heatmaps.shape[0], 0)
        tokens, _ = _pad_time(tokens, start_frame, num_frames)
        token_mask, _ = _pad_time(token_mask, start_frame, num_frames)
        token_conf, _ = _pad_time(token_conf, start_frame, num_frames)

        if visual_mode in {"heatmap_only", "heatmap"}:
            embedding = None
        if embedding is None:
            embedding = torch.zeros(heatmaps.shape[0], embedding_dim)
        embedding = embedding.float()
        if embedding.shape[-1] < embedding_dim:
            embedding = torch.cat([embedding, torch.zeros(embedding.shape[0], embedding_dim - embedding.shape[-1])], dim=-1)
        embedding = embedding[:, :embedding_dim]
        embedding, _ = _pad_time(embedding, start_frame, num_frames)
        return {
            "visual": visual,
            "visual_mask": valid,
            "visual_tokens": tokens.contiguous(),
            "visual_token_mask": token_mask.bool().contiguous(),
            "visual_token_confidence": token_conf.contiguous(),
            "heatmap_embedding": embedding.contiguous(),
        }
    if cache_file.suffix == ".npz":
        npz = np.load(cache_file, allow_pickle=True)
        if "heatmaps" in npz:
            arr = np.asarray(npz["heatmaps"], dtype=np.float32)
        else:
            first_key = npz.files[0]
            arr = np.asarray(npz[first_key], dtype=np.float32)
    else:
        arr = np.load(cache_file, allow_pickle=True)
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            arr = arr.item()
        if isinstance(arr, dict):
            arr = arr.get("heatmaps") or arr.get("features") or next(iter(arr.values()))
        arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, None, None]
    if arr.ndim == 4 and arr.shape[1] not in (expected_channels, 3, 24):
        # Accept [T,H,W,C] caches.
        arr = np.transpose(arr, (0, 3, 1, 2))
    if arr.ndim != 4:
        LOGGER.warning("Unsupported visual cache shape %s in %s; using zeros", arr.shape, cache_file)
        return _empty_visual(num_frames, expected_channels, token_count, token_dim, embedding_dim)
    end = start_frame + num_frames
    chunk = arr[start_frame:end]
    valid = torch.zeros(num_frames, dtype=torch.bool)
    if chunk.shape[0] > 0:
        valid[: chunk.shape[0]] = True
    if chunk.shape[0] < num_frames:
        pad = np.zeros((num_frames - chunk.shape[0], *arr.shape[1:]), dtype=np.float32)
        chunk = np.concatenate([chunk, pad], axis=0)
    tensor = torch.from_numpy(chunk.astype(np.float32, copy=False))
    if tensor.shape[1] < expected_channels:
        pad = torch.zeros(tensor.shape[0], expected_channels - tensor.shape[1], tensor.shape[2], tensor.shape[3])
        tensor = torch.cat([tensor, pad], dim=1)
    out = _empty_visual(num_frames, expected_channels, token_count, token_dim, embedding_dim)
    out["visual"] = tensor[:, :expected_channels].contiguous()
    out["visual_mask"] = valid
    return out


def load_visual_segment(
    cache_file: Path | None,
    start_frame: int,
    num_frames: int,
    expected_channels: int = 24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible loader returning heatmaps and frame mask only."""
    out = load_visual_cache_segment(cache_file, start_frame, num_frames, expected_channels=expected_channels)
    return out["visual"], out["visual_mask"]


def inspect_npz(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    report: dict[str, Any] = {"path": str(path), "keys": []}
    for key in data.files:
        arr = data[key]
        item: dict[str, Any] = {"key": key, "shape": list(arr.shape), "dtype": str(arr.dtype)}
        if np.issubdtype(arr.dtype, np.number) and arr.size:
            item["min"] = float(np.nanmin(arr))
            item["max"] = float(np.nanmax(arr))
        report["keys"].append(item)
    return report
