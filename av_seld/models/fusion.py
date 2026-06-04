from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from av_seld.models.conformer import SinusoidalPositionalEncoding


class VisualTokenEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        d_model: int,
        heads: int = 4,
        layers: int = 1,
        dropout: float = 0.1,
        structured_token_dim: int = 12,
        heatmap_embedding_dim: int = 96,
        use_structured_tokens: bool = True,
        use_heatmap_embedding: bool = True,
        use_heatmap_encoder: bool = True,
    ):
        super().__init__()
        self.use_structured_tokens = use_structured_tokens
        self.use_heatmap_embedding = use_heatmap_embedding
        self.use_heatmap_encoder = use_heatmap_encoder
        self.d_model = d_model
        self.heatmap_encoder = (
            nn.Sequential(
                nn.Conv2d(in_channels, d_model // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(d_model // 2),
                nn.SiLU(),
                nn.Conv2d(d_model // 2, d_model, kernel_size=3, padding=1),
                nn.BatchNorm2d(d_model),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            if use_heatmap_encoder
            else None
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(encoder_layer, num_layers=layers) if layers > 0 else nn.Identity()
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.structured_proj = nn.Sequential(
            nn.LayerNorm(structured_token_dim),
            nn.Linear(structured_token_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.embedding_proj = nn.Sequential(
            nn.LayerNorm(heatmap_embedding_dim),
            nn.Linear(heatmap_embedding_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def _temporal_position(self, b: int, t: int, n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pe = self.pos.pe[:, :t].to(device=device, dtype=dtype)
        return pe.reshape(1, t, 1, self.d_model).expand(b, t, n, self.d_model)

    def forward(
        self,
        visual: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        structured_tokens: torch.Tensor | None = None,
        structured_mask: torch.Tensor | None = None,
        heatmap_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # visual: [B,T,C,H,W]
        b, t, c, h, w = visual.shape
        base_mask = visual_mask.bool() if visual_mask is not None else torch.ones(b, t, dtype=torch.bool, device=visual.device)
        tokens = []
        masks = []

        if self.heatmap_encoder is not None:
            y = self.heatmap_encoder(visual.reshape(b * t, c, h, w)).flatten(1).reshape(b, t, -1)
            y = y * base_mask.unsqueeze(-1).to(dtype=y.dtype)
            y = self.pos(y)
            y = self.temporal(y)
            y = y * base_mask.unsqueeze(-1).to(dtype=y.dtype)
            tokens.append(y)
            masks.append(base_mask)

        token_dtype = tokens[0].dtype if tokens else visual.dtype
        if self.use_heatmap_embedding and heatmap_embedding is not None and heatmap_embedding.numel() > 0:
            emb = self.embedding_proj(heatmap_embedding.to(device=visual.device, dtype=token_dtype))
            emb = emb + self.pos.pe[:, :t].to(device=visual.device, dtype=token_dtype)
            emb = emb * base_mask.unsqueeze(-1).to(dtype=emb.dtype)
            tokens.append(emb)
            masks.append(base_mask)

        if self.use_structured_tokens and structured_tokens is not None and structured_tokens.numel() > 0:
            n = structured_tokens.shape[2]
            st = self.structured_proj(structured_tokens.to(device=visual.device, dtype=token_dtype))
            st = st + self._temporal_position(b, t, n, visual.device, token_dtype)
            if structured_mask is None:
                sm = torch.ones(b, t, n, dtype=torch.bool, device=visual.device)
            else:
                sm = structured_mask.to(device=visual.device).bool()
            sm = sm & base_mask.to(device=visual.device).bool().unsqueeze(-1)
            st = st * sm.unsqueeze(-1).to(dtype=st.dtype)
            tokens.append(st.reshape(b, t * n, -1))
            masks.append(sm.reshape(b, t * n))

        if not tokens:
            empty = torch.zeros(b, t, self.d_model, device=visual.device, dtype=visual.dtype)
            tokens.append(empty)
            masks.append(torch.zeros(b, t, dtype=torch.bool, device=visual.device))

        out = torch.cat(tokens, dim=1)
        out_mask = torch.cat(masks, dim=1) if masks else None
        return self.norm(out), out_mask


class GatedCrossAttention(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_v = nn.LayerNorm(d_model)
        self.cross = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, audio_tokens: torch.Tensor, visual_tokens: torch.Tensor | None, visual_mask: torch.Tensor | None = None) -> torch.Tensor:
        if visual_tokens is None:
            return audio_tokens
        if visual_mask is not None and not visual_mask.any():
            return audio_tokens
        valid_rows = None
        key_padding_mask = None
        if visual_mask is not None:
            valid_mask = visual_mask.bool()
            valid_rows = valid_mask.any(dim=1)
            key_padding_mask = ~valid_mask
            if not valid_rows.all():
                # PyTorch attention returns NaNs when every key is masked for a row.
                # Keep one zero-valued dummy key unmasked, then zero the context below.
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[~valid_rows, 0] = False
                visual_tokens = visual_tokens.clone()
                visual_tokens[~valid_rows] = 0.0
        context, _ = self.cross(
            self.norm_q(audio_tokens),
            self.norm_v(visual_tokens),
            self.norm_v(visual_tokens),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        if valid_rows is not None and not valid_rows.all():
            context = context * valid_rows[:, None, None].to(dtype=context.dtype)
        gate = self.gate(torch.cat([audio_tokens, context], dim=-1))
        return audio_tokens + gate * self.dropout(context)


class AlignedGatedFusion(nn.Module):
    """Fuse frame-aligned visual summaries without cross-time attention."""

    def __init__(self, visual_dim: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.visual_proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, audio_tokens: torch.Tensor, visual_embedding: torch.Tensor, visual_mask: torch.Tensor | None) -> torch.Tensor:
        visual = self.visual_proj(visual_embedding.to(device=audio_tokens.device, dtype=audio_tokens.dtype))
        if visual_mask is not None:
            visual = visual * visual_mask.to(device=audio_tokens.device, dtype=audio_tokens.dtype).unsqueeze(-1)
        gate = self.gate(torch.cat([audio_tokens, visual], dim=-1))
        return audio_tokens + gate * self.dropout(visual)


class VisualSpatialMapAdapter(nn.Module):
    """Learn a class-conditioned spatial skip path from aligned heatmaps."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.class_map = nn.Conv2d(in_channels, num_classes, kernel_size=1)
        nn.init.zeros_(self.class_map.weight)
        nn.init.zeros_(self.class_map.bias)

    def forward(
        self,
        visual: torch.Tensor,
        visual_mask: torch.Tensor | None,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        b, t, c, h, w = visual.shape
        maps = self.class_map(visual.reshape(b * t, c, h, w))
        maps = F.interpolate(maps, size=output_size, mode="bilinear", align_corners=False)
        maps = maps.reshape(b, t, maps.shape[1], *output_size)
        if visual_mask is not None:
            maps = maps * visual_mask.to(device=maps.device, dtype=maps.dtype).view(b, t, 1, 1, 1)
        return maps
