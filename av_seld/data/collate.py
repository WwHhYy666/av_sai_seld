from __future__ import annotations

from typing import Any

import torch


def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    keys_tensor = [
        "audio",
        "visual",
        "visual_mask",
        "visual_tokens",
        "visual_token_mask",
        "visual_token_confidence",
        "heatmap_embedding",
        "frame_indices",
        "activity",
        "energy",
        "peak",
        "distance",
        "distance_mask",
        "centroid",
        "centroid_mask",
    ]
    out: dict[str, Any] = {}
    for key in keys_tensor:
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    out["sequence"] = [item["sequence"] for item in batch]
    out["split_dir"] = [item["split_dir"] for item in batch]
    out["start_frame"] = torch.tensor([item["start_frame"] for item in batch], dtype=torch.long)
    out["audio_path"] = [item["audio_path"] for item in batch]
    out["label_path"] = [item["label_path"] for item in batch]
    return out
