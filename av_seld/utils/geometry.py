from __future__ import annotations

import math
from typing import Iterable

import numpy as np


IMG_W = 360
IMG_H = 180


def clamp_point(x: float, y: float, intensity: float) -> tuple[float, float, float]:
    return (
        float(np.clip(x, 0.0, IMG_W - 1.0)),
        float(np.clip(y, 0.0, IMG_H - 1.0)),
        float(np.clip(intensity, 0.0, 1.0)),
    )


def px_to_azel(x: float, y: float, width: int = IMG_W, height: int = IMG_H) -> tuple[float, float]:
    """Convert equirectangular pixel coordinate to azimuth/elevation degrees."""
    az = (float(x) / float(width)) * 360.0 - 180.0
    el = 90.0 - (float(y) / float(height - 1)) * 180.0
    return az, el


def azel_to_px(az: float, el: float, width: int = IMG_W, height: int = IMG_H) -> tuple[float, float]:
    x = ((float(az) + 180.0) % 360.0) / 360.0 * width
    y = (90.0 - float(el)) / 180.0 * (height - 1)
    return x, y


def top_k_triplets(points: Iterable[Iterable[float]], k: int) -> list[list[float]]:
    arr = np.asarray(list(points), dtype=np.float32)
    if arr.size == 0:
        return []
    arr = arr.reshape(-1, arr.shape[-1])[:, :3]
    arr[:, 0] = np.clip(arr[:, 0], 0, IMG_W - 1)
    arr[:, 1] = np.clip(arr[:, 1], 0, IMG_H - 1)
    arr[:, 2] = np.clip(arr[:, 2], 0, 1)
    if arr.shape[0] > k:
        idx = np.argpartition(arr[:, 2], -k)[-k:]
        arr = arr[idx]
    order = np.argsort(-arr[:, 2])
    return arr[order].astype(float).tolist()


def angular_distance_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    az1, el1 = map(math.radians, px_to_azel(x1, y1))
    az2, el2 = map(math.radians, px_to_azel(x2, y2))
    s = math.sin(el1) * math.sin(el2) + math.cos(el1) * math.cos(el2) * math.cos(az1 - az2)
    return math.degrees(math.acos(max(-1.0, min(1.0, s))))
