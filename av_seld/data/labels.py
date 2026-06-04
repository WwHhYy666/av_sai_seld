from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from scipy import ndimage

try:
    import orjson
except ImportError:  # pragma: no cover - optional speedup
    orjson = None


@dataclass(frozen=True)
class SparseInstance:
    frame: int
    instance_id: int
    category_id: int
    distance: float | None
    points: tuple[tuple[float, float, float], ...]


@dataclass
class LabelSequence:
    path: Path
    sequence: str
    instances_by_frame: dict[int, list[SparseInstance]]
    max_frame_index: int
    categories: set[int]
    has_distance: bool


def sequence_name_from_label(path: Path) -> str:
    stem = path.stem
    return stem[:-4] if stem.endswith("_std") else stem


def label_path_for_sequence(labels_root: Path, split_dir: str, sequence: str) -> Path:
    candidate = labels_root / split_dir / f"{sequence}_std.json"
    if candidate.exists():
        return candidate
    candidate = labels_root / split_dir / f"{sequence}.json"
    if candidate.exists():
        return candidate
    matches = list((labels_root / split_dir).glob(f"{sequence}*.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No label JSON found for {split_dir}/{sequence}")


def sparse_label_cache_path(cache_root: Path, split_dir: str, sequence: str, max_points_per_instance: int) -> Path:
    return cache_root / split_dir / f"{sequence}_mp{int(max_points_per_instance)}.pt"


def fast_max_frame_index(path: Path) -> int:
    """Find the largest metadata frame index without fully materializing segmentations."""
    text = path.read_text(encoding="utf-8")
    values = [int(m.group(1)) for m in re.finditer(r'"metadata_frame_index"\s*:\s*(\d+)', text)]
    return max(values) if values else -1


def _sparsify_points(segmentation: Iterable[Any], max_points: int) -> tuple[tuple[float, float, float], ...]:
    if max_points <= 0:
        return tuple()
    arrays: list[np.ndarray] = []
    for poly in segmentation or []:
        if not isinstance(poly, list):
            continue
        arr = np.asarray(poly, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 3 and arr.size:
            arrays.append(arr[:, :3])
    if not arrays:
        return tuple()
    arr = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)
    arr[:, 0] = np.clip(arr[:, 0], 0.0, 359.0)
    arr[:, 1] = np.clip(arr[:, 1], 0.0, 179.0)
    arr[:, 2] = np.clip(arr[:, 2], 0.0, 1.0)
    if arr.shape[0] > max_points:
        k_peak = max(1, int(max_points * 0.75))
        peak_idx = np.argpartition(arr[:, 2], -k_peak)[-k_peak:]
        extent_n = max_points - k_peak
        if extent_n > 0:
            stride = max(1, arr.shape[0] // extent_n)
            extent_idx = np.arange(0, arr.shape[0], stride, dtype=np.int64)[:extent_n]
            idx = np.unique(np.concatenate([peak_idx, extent_idx]))
        else:
            idx = peak_idx
        arr = arr[idx]
        if arr.shape[0] > max_points:
            arr = arr[np.argsort(-arr[:, 2])[:max_points]]
    order = np.argsort(-arr[:, 2])
    arr = arr[order]
    return tuple((float(row[0]), float(row[1]), float(row[2])) for row in arr)


@lru_cache(maxsize=256)
def load_label_sequence_cached(path_str: str, max_points_per_instance: int = 96) -> LabelSequence:
    path = Path(path_str)
    if orjson is not None:
        data = orjson.loads(path.read_bytes())
    else:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    by_frame: dict[int, list[SparseInstance]] = defaultdict(list)
    max_frame = -1
    categories: set[int] = set()
    has_distance = False
    for ann in data.get("annotations", []):
        try:
            frame = int(ann["metadata_frame_index"])
            category_id = int(ann["category_id"])
        except (KeyError, TypeError, ValueError):
            continue
        if category_id < 0:
            continue
        points = _sparsify_points(ann.get("segmentation", []), max_points=max_points_per_instance)
        if not points:
            continue
        distance = ann.get("distance")
        if distance is not None:
            try:
                distance = float(distance)
                has_distance = True
            except (TypeError, ValueError):
                distance = None
        instance_id = int(ann.get("instance_id", len(by_frame[frame])))
        inst = SparseInstance(frame, instance_id, category_id, distance, points)
        by_frame[frame].append(inst)
        max_frame = max(max_frame, frame)
        categories.add(category_id)
    return LabelSequence(
        path=path,
        sequence=sequence_name_from_label(path),
        instances_by_frame=dict(by_frame),
        max_frame_index=max_frame,
        categories=categories,
        has_distance=has_distance,
    )


def save_sparse_label_cache(label_seq: LabelSequence, path: Path, max_points_per_instance: int) -> None:
    frames: list[int] = []
    instance_ids: list[int] = []
    category_ids: list[int] = []
    distances: list[float] = []
    offsets = [0]
    all_points: list[tuple[float, float, float]] = []
    for frame in sorted(label_seq.instances_by_frame):
        for inst in label_seq.instances_by_frame[frame]:
            frames.append(int(inst.frame))
            instance_ids.append(int(inst.instance_id))
            category_ids.append(int(inst.category_id))
            distances.append(float("nan") if inst.distance is None else float(inst.distance))
            all_points.extend(inst.points)
            offsets.append(len(all_points))
    path.parent.mkdir(parents=True, exist_ok=True)
    points = torch.tensor(all_points, dtype=torch.float16) if all_points else torch.zeros(0, 3, dtype=torch.float16)
    torch.save(
        {
            "path": str(label_seq.path),
            "sequence": label_seq.sequence,
            "max_points_per_instance": int(max_points_per_instance),
            "max_frame_index": int(label_seq.max_frame_index),
            "categories": sorted(int(c) for c in label_seq.categories),
            "has_distance": bool(label_seq.has_distance),
            "frames": torch.tensor(frames, dtype=torch.int32),
            "instance_ids": torch.tensor(instance_ids, dtype=torch.int32),
            "category_ids": torch.tensor(category_ids, dtype=torch.int16),
            "distances": torch.tensor(distances, dtype=torch.float32),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "points": points,
        },
        path,
    )


@lru_cache(maxsize=256)
def load_sparse_label_sequence_cached(cache_path_str: str) -> LabelSequence:
    cache_path = Path(cache_path_str)
    obj = torch.load(cache_path, map_location="cpu")
    frames = obj["frames"].tolist()
    instance_ids = obj["instance_ids"].tolist()
    category_ids = obj["category_ids"].tolist()
    distances = obj["distances"].tolist()
    offsets = obj["offsets"].tolist()
    points = obj["points"].float().numpy()
    by_frame: dict[int, list[SparseInstance]] = defaultdict(list)
    categories: set[int] = set()
    has_distance = bool(obj.get("has_distance", False))
    for i, frame in enumerate(frames):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        pts = tuple(tuple(float(v) for v in row) for row in points[start:end])
        dist = None if np.isnan(distances[i]) else float(distances[i])
        category_id = int(category_ids[i])
        inst = SparseInstance(
            frame=int(frame),
            instance_id=int(instance_ids[i]),
            category_id=category_id,
            distance=dist,
            points=pts,
        )
        by_frame[int(frame)].append(inst)
        categories.add(category_id)
    return LabelSequence(
        path=Path(str(obj.get("path", cache_path))),
        sequence=str(obj.get("sequence", cache_path.stem)),
        instances_by_frame=dict(by_frame),
        max_frame_index=int(obj.get("max_frame_index", max(frames) if frames else -1)),
        categories=categories,
        has_distance=has_distance,
    )


@lru_cache(maxsize=256)
def load_sparse_label_cache_raw(cache_path_str: str) -> dict[str, Any]:
    return torch.load(cache_path_str, map_location="cpu")


def load_label_sequence(
    path: Path,
    max_points_per_instance: int = 96,
    cache_root: Path | None = None,
    split_dir: str | None = None,
    sequence: str | None = None,
    require_cache: bool = False,
) -> LabelSequence:
    if cache_root is not None:
        seq = sequence or sequence_name_from_label(path)
        split = split_dir or path.parent.name
        cache_path = sparse_label_cache_path(cache_root, split, seq, int(max_points_per_instance))
        if cache_path.exists():
            return load_sparse_label_sequence_cached(str(cache_path))
        if require_cache:
            raise FileNotFoundError(f"Missing sparse label cache: {cache_path}")
    return load_label_sequence_cached(str(path), int(max_points_per_instance))


def render_targets_from_sparse_cache(
    cache_path: Path,
    start_frame: int,
    num_frames: int,
    num_classes: int,
    map_height: int,
    map_width: int,
    distance_scale_cm: float = 500.0,
) -> dict[str, torch.Tensor]:
    obj = load_sparse_label_cache_raw(str(cache_path))
    activity = np.zeros((num_frames, num_classes), dtype=np.float32)
    energy = np.zeros((num_frames, num_classes, map_height, map_width), dtype=np.float32)
    peak = np.zeros_like(energy)
    distance = np.zeros_like(energy)
    distance_mask = np.zeros_like(energy)

    frames = obj["frames"].numpy()
    end_frame = start_frame + num_frames
    inst_idx = np.where((frames >= start_frame) & (frames < end_frame))[0]
    if inst_idx.size == 0:
        return {
            "activity": torch.from_numpy(activity),
            "energy": torch.from_numpy(energy),
            "peak": torch.from_numpy(peak),
            "distance": torch.from_numpy(distance),
            "distance_mask": torch.from_numpy(distance_mask),
        }
    category_ids = obj["category_ids"].numpy()
    distances = obj["distances"].numpy()
    offsets = obj["offsets"].numpy()
    points = obj["points"].float().numpy()
    sx = map_width / 360.0
    sy = map_height / 180.0
    for i in inst_idx:
        local_t = int(frames[i] - start_frame)
        c = int(category_ids[i])
        if c < 0 or c >= num_classes:
            continue
        start = int(offsets[i])
        end = int(offsets[i + 1])
        pts = points[start:end]
        if pts.size == 0:
            continue
        activity[local_t, c] = 1.0
        xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1)
        ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1)
        vals = np.clip(pts[:, 2], 0.0, 1.0)
        flat_idx = ys * map_width + xs
        emap = energy[local_t, c].reshape(-1)
        np.maximum.at(emap, flat_idx, vals)
        dist = float(distances[i])
        if not np.isnan(dist):
            unique_idx = np.unique(flat_idx)
            dmap = distance[local_t, c].reshape(-1)
            mmap = distance_mask[local_t, c].reshape(-1)
            dmap[unique_idx] = dist / float(distance_scale_cm)
            mmap[unique_idx] = 1.0
        best = int(np.argmax(vals))
        peak[local_t, c, ys[best], xs[best]] = 1.0

    return {
        "activity": torch.from_numpy(activity),
        "energy": torch.from_numpy(np.clip(energy, 0.0, 1.0)),
        "peak": torch.from_numpy(peak),
        "distance": torch.from_numpy(np.clip(distance, 0.0, 10.0)),
        "distance_mask": torch.from_numpy(distance_mask),
    }


def render_targets(
    label_seq: LabelSequence,
    start_frame: int,
    num_frames: int,
    num_classes: int,
    map_height: int,
    map_width: int,
    distance_scale_cm: float = 500.0,
) -> dict[str, torch.Tensor]:
    """Render sparse JSON instances into low-resolution multitask targets."""
    activity = np.zeros((num_frames, num_classes), dtype=np.float32)
    energy = np.zeros((num_frames, num_classes, map_height, map_width), dtype=np.float32)
    peak = np.zeros_like(energy)
    distance = np.zeros_like(energy)
    distance_mask = np.zeros_like(energy)

    sx = map_width / 360.0
    sy = map_height / 180.0
    for local_t in range(num_frames):
        frame = start_frame + local_t
        for inst in label_seq.instances_by_frame.get(frame, []):
            c = inst.category_id
            if c < 0 or c >= num_classes:
                continue
            activity[local_t, c] = 1.0
            pts = np.asarray(inst.points, dtype=np.float32)
            xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1)
            ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1)
            vals = np.clip(pts[:, 2], 0.0, 1.0)
            flat_idx = ys * map_width + xs
            emap = energy[local_t, c].reshape(-1)
            np.maximum.at(emap, flat_idx, vals)
            if inst.distance is not None:
                unique_idx = np.unique(flat_idx)
                dmap = distance[local_t, c].reshape(-1)
                mmap = distance_mask[local_t, c].reshape(-1)
                dmap[unique_idx] = float(inst.distance) / float(distance_scale_cm)
                mmap[unique_idx] = 1.0
            best = int(np.argmax(vals))
            peak[local_t, c, ys[best], xs[best]] = 1.0

    return {
        "activity": torch.from_numpy(activity),
        "energy": torch.from_numpy(np.clip(energy, 0.0, 1.0)),
        "peak": torch.from_numpy(peak),
        "distance": torch.from_numpy(np.clip(distance, 0.0, 10.0)),
        "distance_mask": torch.from_numpy(distance_mask),
    }


def summarize_labels(labels_root: Path, max_files: int | None = None) -> dict[str, Any]:
    files = sorted(labels_root.rglob("*.json"))
    if max_files is not None:
        files = files[:max_files]
    folders: dict[str, int] = {}
    max_frames: dict[str, int] = {}
    for path in files:
        folders[path.parent.name] = folders.get(path.parent.name, 0) + 1
        max_frames[str(path.relative_to(labels_root))] = fast_max_frame_index(path)
    return {"num_files": len(files), "folders": folders, "max_frames_sample": max_frames}

# ---------------------------------------------------------------------
# Fix-2 overrides: Gaussian-splatted targets and centroid supervision.
# ---------------------------------------------------------------------

def _fix2_render_points_gaussian(target_map: np.ndarray, pts: np.ndarray, map_height: int, map_width: int, sigma_deg: float = 6.0, radius_deg: float = 18.0) -> None:
    if pts.size == 0:
        return
    pts = pts[:, :3].astype(np.float32, copy=False)
    sparse = np.zeros_like(target_map, dtype=np.float32)
    xs = np.clip(np.floor(pts[:, 0] * (map_width / 360.0)).astype(np.int64), 0, map_width - 1)
    ys = np.clip(np.floor(pts[:, 1] * (map_height / 180.0)).astype(np.int64), 0, map_height - 1)
    vals = np.clip(pts[:, 2], 0.0, 1.0)
    np.maximum.at(sparse.reshape(-1), ys * map_width + xs, vals)
    if not np.any(sparse):
        return
    sigma_y = max(0.01, float(sigma_deg) / (180.0 / float(map_height)))
    sigma_x = max(0.01, float(sigma_deg) / (360.0 / float(map_width)))
    blob = ndimage.gaussian_filter(sparse, sigma=(sigma_y, sigma_x), mode=("nearest", "wrap"))
    if float(blob.max()) > 1e-6:
        blob = blob * (float(sparse.max()) / float(blob.max()))
    blob[blob < 0.015] = 0.0
    np.maximum(target_map, np.clip(blob, 0.0, 1.0), out=target_map)


def _fix2_centroid_from_points(pts: np.ndarray) -> tuple[float, float, float]:
    if pts.size == 0:
        return 0.0, 0.0, 0.0
    w = np.clip(pts[:, 2].astype(np.float32), 0.0, 1.0)
    if float(w.sum()) <= 1e-6:
        w = np.ones_like(w, dtype=np.float32)
    theta = pts[:, 0].astype(np.float32) / 360.0 * (2.0 * np.pi)
    ang = np.arctan2(float((np.sin(theta) * w).sum()), float((np.cos(theta) * w).sum()))
    if ang < 0:
        ang += 2.0 * np.pi
    x01 = float(ang / (2.0 * np.pi))
    y01 = float((pts[:, 1].astype(np.float32) * w).sum() / max(1e-6, float(w.sum())) / 180.0)
    return x01, float(np.clip(y01, 0.0, 1.0)), float(w.sum())


def _fix2_add_centroid(centroid: np.ndarray, centroid_mask: np.ndarray, centroid_mass: np.ndarray, t: int, c: int, pts: np.ndarray) -> None:
    x01, y01, mass = _fix2_centroid_from_points(pts)
    if mass <= 0:
        return
    old = float(centroid_mass[t, c])
    if old <= 0:
        centroid[t, c] = [x01, y01]; centroid_mass[t, c] = mass; centroid_mask[t, c] = 1.0; return
    th0 = float(centroid[t, c, 0]) * 2.0 * np.pi; th1 = x01 * 2.0 * np.pi
    sx = np.sin(th0) * old + np.sin(th1) * mass; cx = np.cos(th0) * old + np.cos(th1) * mass
    th = np.arctan2(sx, cx)
    if th < 0: th += 2.0 * np.pi
    total = old + mass
    centroid[t, c, 0] = float(th / (2.0 * np.pi))
    centroid[t, c, 1] = float((centroid[t, c, 1] * old + y01 * mass) / total)
    centroid_mass[t, c] = total; centroid_mask[t, c] = 1.0


def _fix2_empty_targets(num_frames: int, num_classes: int, map_height: int, map_width: int) -> dict[str, torch.Tensor]:
    z = np.zeros((num_frames, num_classes, map_height, map_width), dtype=np.float32)
    return {
        'activity': torch.from_numpy(np.zeros((num_frames, num_classes), dtype=np.float32)),
        'energy': torch.from_numpy(z.copy()), 'peak': torch.from_numpy(z.copy()),
        'distance': torch.from_numpy(z.copy()), 'distance_mask': torch.from_numpy(z.copy()),
        'centroid': torch.from_numpy(np.zeros((num_frames, num_classes, 2), dtype=np.float32)),
        'centroid_mask': torch.from_numpy(np.zeros((num_frames, num_classes), dtype=np.float32)),
    }


def render_targets_from_sparse_cache(cache_path: Path, start_frame: int, num_frames: int, num_classes: int, map_height: int, map_width: int, distance_scale_cm: float = 500.0) -> dict[str, torch.Tensor]:
    obj = load_sparse_label_cache_raw(str(cache_path))
    out = _fix2_empty_targets(num_frames, num_classes, map_height, map_width)
    activity = out['activity'].numpy(); energy = out['energy'].numpy(); peak = out['peak'].numpy(); distance = out['distance'].numpy(); distance_mask = out['distance_mask'].numpy(); centroid = out['centroid'].numpy(); centroid_mask = out['centroid_mask'].numpy(); centroid_mass = np.zeros((num_frames, num_classes), dtype=np.float32)
    frames = obj['frames'].numpy(); idxs = np.where((frames >= start_frame) & (frames < start_frame + num_frames))[0]
    category_ids = obj['category_ids'].numpy(); distances = obj['distances'].numpy(); offsets = obj['offsets'].numpy(); points = obj['points'].float().numpy()
    sx = map_width / 360.0; sy = map_height / 180.0
    for i in idxs:
        lt = int(frames[i] - start_frame); c = int(category_ids[i])
        if c < 0 or c >= num_classes: continue
        pts = points[int(offsets[i]):int(offsets[i + 1])].astype(np.float32, copy=False)
        if pts.size == 0: continue
        activity[lt, c] = 1.0; _fix2_render_points_gaussian(energy[lt, c], pts, map_height, map_width); _fix2_add_centroid(centroid, centroid_mask, centroid_mass, lt, c, pts)
        xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1); ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1); vals = np.clip(pts[:, 2], 0.0, 1.0)
        best = int(np.argmax(vals)); peak[lt, c, ys[best], xs[best]] = 1.0
        dist = float(distances[i])
        if not np.isnan(dist):
            m = energy[lt, c] > 0.03; distance[lt, c][m] = dist / float(distance_scale_cm); distance_mask[lt, c][m] = 1.0
    return out


def render_targets(label_seq: LabelSequence, start_frame: int, num_frames: int, num_classes: int, map_height: int, map_width: int, distance_scale_cm: float = 500.0) -> dict[str, torch.Tensor]:
    out = _fix2_empty_targets(num_frames, num_classes, map_height, map_width)
    activity = out['activity'].numpy(); energy = out['energy'].numpy(); peak = out['peak'].numpy(); distance = out['distance'].numpy(); distance_mask = out['distance_mask'].numpy(); centroid = out['centroid'].numpy(); centroid_mask = out['centroid_mask'].numpy(); centroid_mass = np.zeros((num_frames, num_classes), dtype=np.float32)
    sx = map_width / 360.0; sy = map_height / 180.0
    for lt in range(num_frames):
        for inst in label_seq.instances_by_frame.get(start_frame + lt, []):
            c = int(inst.category_id)
            if c < 0 or c >= num_classes: continue
            pts = np.asarray(inst.points, dtype=np.float32)
            if pts.size == 0: continue
            activity[lt, c] = 1.0; _fix2_render_points_gaussian(energy[lt, c], pts, map_height, map_width); _fix2_add_centroid(centroid, centroid_mask, centroid_mass, lt, c, pts)
            xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1); ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1); vals = np.clip(pts[:, 2], 0.0, 1.0)
            best = int(np.argmax(vals)); peak[lt, c, ys[best], xs[best]] = 1.0
            if inst.distance is not None:
                m = energy[lt, c] > 0.03; distance[lt, c][m] = float(inst.distance) / float(distance_scale_cm); distance_mask[lt, c][m] = 1.0
    return out
