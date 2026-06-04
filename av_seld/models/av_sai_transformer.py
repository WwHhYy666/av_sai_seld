from __future__ import annotations

import torch
from torch import nn

from av_seld.models.conformer import AudioFeatureStem, ConformerBlock, SinusoidalPositionalEncoding
from av_seld.models.decoder import DenseSAIDecoder
from av_seld.models.fusion import AlignedGatedFusion, GatedCrossAttention, VisualSpatialMapAdapter, VisualTokenEncoder


class AVSAIConformer(nn.Module):
    """Transformer/Conformer audio-visual SAI-SELD network."""

    def __init__(self, cfg: dict):
        super().__init__()
        model_cfg = cfg.get("model", {})
        visual_cfg = cfg.get("visual", {})
        self.num_classes = int(cfg.get("num_classes", 13))
        self.d_model = int(model_cfg.get("d_model", 192))
        self.audio_only = bool(model_cfg.get("audio_only", False)) or not bool(visual_cfg.get("enabled", True))
        heads = int(model_cfg.get("heads", 6))
        dropout = float(model_cfg.get("dropout", 0.1))
        self.audio_stem = AudioFeatureStem(int(model_cfg.get("audio_in_channels", 22)), self.d_model, dropout)
        self.pos = SinusoidalPositionalEncoding(self.d_model)
        self.use_aligned_visual_prior = bool(model_cfg.get("use_aligned_visual_prior", False))
        self.use_aligned_visual_fusion = bool(model_cfg.get("use_aligned_visual_fusion", False))
        self.use_global_visual_attention = bool(model_cfg.get("use_global_visual_attention", True))
        self.use_visual_spatial_prior = bool(model_cfg.get("use_visual_spatial_prior", False))
        self.map_height = int(model_cfg.get("map_height", 45))
        self.map_width = int(model_cfg.get("map_width", 90))
        visual_embedding_dim = int(visual_cfg.get("heatmap_embedding_dim", int(visual_cfg.get("heatmap_channels", 24)) * 4))
        self.aligned_visual_fusion = (
            AlignedGatedFusion(visual_embedding_dim, self.d_model, dropout=dropout)
            if not self.audio_only and self.use_aligned_visual_fusion
            else None
        )
        self.visual_energy_adapter = (
            VisualSpatialMapAdapter(int(visual_cfg.get("heatmap_channels", 24)), self.num_classes)
            if not self.audio_only and self.use_visual_spatial_prior
            else None
        )
        self.visual_peak_adapter = (
            VisualSpatialMapAdapter(int(visual_cfg.get("heatmap_channels", 24)), self.num_classes)
            if not self.audio_only and self.use_visual_spatial_prior
            else None
        )
        self.visual_prior_proj = (
            nn.Sequential(
                nn.LayerNorm(5),
                nn.Linear(5, self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model, self.d_model),
            )
            if self.use_aligned_visual_prior
            else None
        )
        self.encoder = nn.ModuleList(
            [
                ConformerBlock(
                    self.d_model,
                    heads=heads,
                    ff_mult=int(model_cfg.get("ff_mult", 4)),
                    conv_kernel=int(model_cfg.get("conv_kernel", 15)),
                    dropout=dropout,
                )
                for _ in range(int(model_cfg.get("conformer_layers", 4)))
            ]
        )
        self.visual_encoder = None
        self.fusion = None
        if not self.audio_only and self.use_global_visual_attention:
            visual_mode = str(visual_cfg.get("visual_mode", "structured_tokens"))
            use_heatmap_encoder = bool(visual_cfg.get("use_heatmap_encoder", visual_mode not in {"heatmap_embedding", "embedding_only"}))
            self.visual_encoder = VisualTokenEncoder(
                in_channels=int(visual_cfg.get("heatmap_channels", 24)),
                d_model=self.d_model,
                heads=heads,
                layers=int(model_cfg.get("visual_layers", 1)),
                dropout=dropout,
                structured_token_dim=int(visual_cfg.get("structured_token_dim", 12)),
                heatmap_embedding_dim=visual_embedding_dim,
                use_structured_tokens=bool(visual_cfg.get("use_structured_tokens", True)),
                use_heatmap_embedding=bool(visual_cfg.get("use_heatmap_embedding", True)),
                use_heatmap_encoder=use_heatmap_encoder,
            )
            self.fusion = GatedCrossAttention(self.d_model, heads=heads, dropout=dropout)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=heads,
            dim_feedforward=self.d_model * int(model_cfg.get("ff_mult", 4)),
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.temporal_decoder = nn.TransformerEncoder(decoder_layer, num_layers=int(model_cfg.get("decoder_layers", 2)))
        self.heads = DenseSAIDecoder(
            d_model=self.d_model,
            num_classes=self.num_classes,
            map_height=self.map_height,
            map_width=self.map_width,
            dropout=dropout,
            map_rank=int(model_cfg.get("map_rank", 32)),
            cfg=model_cfg,
        )

    def _aligned_visual_prior_features(self, heatmap_embedding: torch.Tensor) -> torch.Tensor:
        b, t, d = heatmap_embedding.shape
        if d % 8 != 0:
            return torch.zeros(b, t, 5, device=heatmap_embedding.device, dtype=heatmap_embedding.dtype)
        stats = heatmap_embedding.view(b, t, d // 8, 8)
        weight = stats[..., 0].clamp_min(0.0)
        denom = weight.sum(dim=-1).clamp_min(1e-6)
        x = stats[..., 6].clamp(0.0, 1.0)
        y = stats[..., 7].clamp(0.0, 1.0)
        theta = x * (2.0 * torch.pi)
        sin_x = (torch.sin(theta) * weight).sum(dim=-1) / denom
        cos_x = (torch.cos(theta) * weight).sum(dim=-1) / denom
        mean_y = (y * weight).sum(dim=-1) / denom
        conf = weight.amax(dim=-1)
        area = stats[..., 3].clamp_min(0.0).sum(dim=-1).clamp(0.0, 1.0)
        return torch.stack([sin_x, cos_x, mean_y, conf, area], dim=-1)

    def _aligned_visual_prior_xy(self, heatmap_embedding: torch.Tensor) -> torch.Tensor | None:
        if heatmap_embedding.shape[-1] % 8 != 0:
            return None
        prior = self._aligned_visual_prior_features(heatmap_embedding)
        theta = torch.atan2(prior[..., 0], prior[..., 1])
        theta = torch.where(theta < 0, theta + 2.0 * torch.pi, theta)
        return torch.stack([theta / (2.0 * torch.pi), prior[..., 2].clamp(0.0, 1.0)], dim=-1)

    def forward(
        self,
        audio: torch.Tensor,
        visual: torch.Tensor | None = None,
        visual_mask: torch.Tensor | None = None,
        visual_tokens: torch.Tensor | None = None,
        visual_token_mask: torch.Tensor | None = None,
        heatmap_embedding: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        tokens = self.audio_stem(audio)
        tokens = self.pos(tokens)
        for block in self.encoder:
            tokens = block(tokens)
        if self.aligned_visual_fusion is not None and heatmap_embedding is not None and heatmap_embedding.numel() > 0:
            tokens = self.aligned_visual_fusion(tokens, heatmap_embedding, visual_mask)
        if self.visual_encoder is not None and visual is not None:
            encoded_visual, encoded_mask = self.visual_encoder(
                visual,
                visual_mask,
                structured_tokens=visual_tokens,
                structured_mask=visual_token_mask,
                heatmap_embedding=heatmap_embedding,
            )
            tokens = self.fusion(tokens, encoded_visual, encoded_mask)
        coord_prior_xy = None
        if self.use_aligned_visual_prior and heatmap_embedding is not None and heatmap_embedding.numel() > 0:
            heatmap_embedding = heatmap_embedding.to(device=tokens.device, dtype=tokens.dtype)
            coord_prior_xy = self._aligned_visual_prior_xy(heatmap_embedding)
        if self.visual_prior_proj is not None and coord_prior_xy is not None:
            prior = self._aligned_visual_prior_features(heatmap_embedding)
            if visual_mask is not None:
                prior = prior * visual_mask.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
            tokens = tokens + self.visual_prior_proj(prior)
        tokens = self.temporal_decoder(tokens)
        outputs = self.heads(tokens, coord_prior_xy=coord_prior_xy)
        if self.visual_energy_adapter is not None and visual is not None and visual.numel() > 0:
            visual_energy = self.visual_energy_adapter(visual, visual_mask, (self.map_height, self.map_width))
            visual_peak = self.visual_peak_adapter(visual, visual_mask, (self.map_height, self.map_width))
            outputs["energy_logits"] = outputs["energy_logits"] + visual_energy
            outputs["peak_logits"] = outputs["peak_logits"] + visual_peak
            outputs["visual_energy_logits"] = visual_energy
            outputs["visual_peak_logits"] = visual_peak
        return outputs


def build_model(cfg: dict) -> AVSAIConformer:
    return AVSAIConformer(cfg)
