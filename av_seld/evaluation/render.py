from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from av_seld.utils.geometry import px_to_azel


def _limited_points(poly: list, max_points: int = 96):
    if len(poly) <= max_points:
        return poly
    stride = max(1, len(poly) // max_points)
    return poly[::stride][:max_points]


def render_annotation_map(ann: dict, height: int = 180, width: int = 360, sigma_deg: float = 6.0) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    sigma = math.radians(sigma_deg)
    inv_2sigma2 = 1.0 / (2.0 * sigma * sigma)
    cutoff = math.radians(sigma_deg * 4.0)
    ys_grid = np.arange(height, dtype=np.float32)
    xs_grid = np.arange(width, dtype=np.float32)
    el_grid = np.radians(90.0 - (ys_grid / (height - 1)) * 180.0)
    az_grid = np.radians((xs_grid / width) * 360.0 - 180.0)
    cos_el = np.cos(el_grid)
    for poly in ann.get("segmentation", []) or []:
        for pt in _limited_points(poly):
            if not isinstance(pt, (list, tuple)) or len(pt) < 3:
                continue
            x, y, energy = float(pt[0]), float(pt[1]), float(pt[2])
            az0_deg, el0_deg = px_to_azel(x, y, width=width, height=height)
            az0 = math.radians(az0_deg)
            el0 = math.radians(el0_deg)
            el_lo, el_hi = max(-math.pi / 2, el0 - cutoff), min(math.pi / 2, el0 + cutoff)
            r0 = max(0, int(math.floor((math.pi / 2 - el_hi) / math.pi * (height - 1))))
            r1 = min(height, int(math.ceil((math.pi / 2 - el_lo) / math.pi * (height - 1))) + 1)
            if r0 >= r1:
                continue
            az_half = min(math.pi, cutoff / max(math.cos(el0), 0.087))
            c0 = int(math.floor((az0 - az_half + math.pi) / (2 * math.pi) * width))
            c1 = int(math.ceil((az0 + az_half + math.pi) / (2 * math.pi) * width)) + 1

            def add_cols(start: int, end: int) -> None:
                if start >= end:
                    return
                az = az_grid[start:end]
                el = el_grid[r0:r1]
                hav_el = np.sin((el - el0) / 2) ** 2
                hav_az = np.sin((az - az0) / 2) ** 2
                hav = hav_el[:, None] + math.cos(el0) * cos_el[r0:r1, None] * hav_az[None, :]
                canvas[r0:r1, start:end] += float(energy) * np.exp(-2.0 * hav * inv_2sigma2)

            if c0 >= 0 and c1 <= width:
                add_cols(c0, c1)
            else:
                add_cols(c0 % width, width)
                add_cols(0, c1 % width)
    return np.clip(canvas, 0.0, 1.0)


def render_annotations_by_class(annotations: list[dict], height: int = 180, width: int = 360, sigma_deg: float = 6.0, num_classes: int = 13) -> dict[tuple[int, int], np.ndarray]:
    maps: dict[tuple[int, int], np.ndarray] = {}
    for ann in annotations:
        try:
            frame = int(ann["metadata_frame_index"])
            category = int(ann["category_id"])
        except Exception:
            continue
        if category < 0 or category >= num_classes:
            continue
        key = (frame, category)
        maps.setdefault(key, np.zeros((height, width), dtype=np.float32))
        canvas = maps[key]
        for poly in ann.get("segmentation", []) or []:
            for pt in _limited_points(poly):
                if not isinstance(pt, (list, tuple)) or len(pt) < 3:
                    continue
                try:
                    x = int(np.clip(round(float(pt[0]) / 359.0 * (width - 1)), 0, width - 1))
                    y = int(np.clip(round(float(pt[1]) / 179.0 * (height - 1)), 0, height - 1))
                    energy = float(np.clip(float(pt[2]), 0.0, 1.0))
                except Exception:
                    continue
                if energy > canvas[y, x]:
                    canvas[y, x] = energy
    if sigma_deg > 0:
        sigma_y = max(0.01, float(sigma_deg) / (180.0 / float(height)))
        sigma_x = max(0.01, float(sigma_deg) / (360.0 / float(width)))
        for key, canvas in list(maps.items()):
            maps[key] = np.clip(
                ndimage.gaussian_filter(canvas, sigma=(sigma_y, sigma_x), mode=("nearest", "wrap")),
                0.0,
                1.0,
            )
    return maps
