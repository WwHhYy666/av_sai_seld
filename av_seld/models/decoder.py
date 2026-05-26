from __future__ import annotations

import torch
from torch import nn


class DenseSAIDecoder(nn.Module):
    def __init__(self, d_model: int, num_classes: int, map_height: int, map_width: int, dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.map_height = map_height
        self.map_width = map_width
        out = num_classes * map_height * map_width
        self.activity = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))
        self.energy = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, out))
        self.peak = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, out))
        self.distance = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, out))

    def _map(self, x: torch.Tensor, head: nn.Module) -> torch.Tensor:
        b, t, _ = x.shape
        y = head(x)
        return y.view(b, t, self.num_classes, self.map_height, self.map_width)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "activity_logits": self.activity(tokens),
            "energy_logits": self._map(tokens, self.energy),
            "peak_logits": self._map(tokens, self.peak),
            "distance_raw": self._map(tokens, self.distance),
        }
