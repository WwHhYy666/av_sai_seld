from __future__ import annotations

import torch
from torch import nn

from av_seld.models.conformer import AudioFeatureStem, ConformerBlock, SinusoidalPositionalEncoding
from av_seld.models.decoder import DenseSAIDecoder
from av_seld.models.fusion import GatedCrossAttention, VisualTokenEncoder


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
        if not self.audio_only:
            visual_mode = str(visual_cfg.get("visual_mode", "structured_tokens"))
            use_heatmap_encoder = bool(visual_cfg.get("use_heatmap_encoder", visual_mode not in {"heatmap_embedding", "embedding_only"}))
            self.visual_encoder = VisualTokenEncoder(
                in_channels=int(visual_cfg.get("heatmap_channels", 24)),
                d_model=self.d_model,
                heads=heads,
                layers=int(model_cfg.get("visual_layers", 1)),
                dropout=dropout,
                structured_token_dim=int(visual_cfg.get("structured_token_dim", 12)),
                heatmap_embedding_dim=int(visual_cfg.get("heatmap_embedding_dim", int(visual_cfg.get("heatmap_channels", 24)) * 4)),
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
            map_height=int(model_cfg.get("map_height", 45)),
            map_width=int(model_cfg.get("map_width", 90)),
            dropout=dropout,
        )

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
        if self.visual_encoder is not None and visual is not None:
            encoded_visual, encoded_mask = self.visual_encoder(
                visual,
                visual_mask,
                structured_tokens=visual_tokens,
                structured_mask=visual_token_mask,
                heatmap_embedding=heatmap_embedding,
            )
            tokens = self.fusion(tokens, encoded_visual, encoded_mask)
        tokens = self.temporal_decoder(tokens)
        return self.heads(tokens)


def build_model(cfg: dict) -> AVSAIConformer:
    return AVSAIConformer(cfg)
