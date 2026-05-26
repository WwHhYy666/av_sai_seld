from __future__ import annotations

import torch


class FeatureAugmentor:
    """Lightweight augmentation that keeps spatial labels synchronized."""

    def __init__(self, cfg: dict):
        aug = cfg.get("augment", {})
        self.enabled = bool(aug.get("enabled", True))
        self.gain_db = float(aug.get("audio_gain_db", 0.0))
        self.noise_std = float(aug.get("additive_noise_std", 0.0))
        self.channel_dropout_prob = float(aug.get("channel_dropout_prob", 0.0))
        self.channel_noise_std = float(aug.get("channel_noise_std", 0.0))
        self.time_mask = int(aug.get("spec_time_mask", 0))
        self.freq_mask = int(aug.get("spec_freq_mask", 0))
        self.missing_modality_dropout = float(aug.get("missing_modality_dropout", 0.0))
        self.visual_feature_dropout_prob = float(aug.get("visual_feature_dropout_prob", 0.0))
        self.visual_token_dropout_prob = float(aug.get("visual_token_dropout_prob", 0.0))
        self.visual_noise_std = float(aug.get("visual_noise_std", 0.0))

    def __call__(self, audio: torch.Tensor, visual: torch.Tensor, visual_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.enabled:
            return audio, visual, visual_mask
        if self.gain_db > 0:
            gain = torch.empty(1).uniform_(-self.gain_db, self.gain_db).item()
            audio = audio * (10.0 ** (gain / 20.0))
        if self.noise_std > 0:
            audio = audio + torch.randn_like(audio) * self.noise_std
        if self.channel_dropout_prob > 0 and torch.rand(1).item() < self.channel_dropout_prob:
            ch = torch.randint(0, audio.shape[-1], (1,)).item()
            audio[..., ch] = 0.0
        if self.channel_noise_std > 0:
            audio = audio + torch.randn_like(audio) * self.channel_noise_std
        if self.time_mask > 0 and audio.shape[0] > 1:
            width = int(torch.randint(1, min(self.time_mask, audio.shape[0]) + 1, (1,)).item())
            start = int(torch.randint(0, audio.shape[0] - width + 1, (1,)).item())
            audio[start : start + width] = 0.0
        if self.freq_mask > 0 and audio.shape[1] > 1:
            width = int(torch.randint(1, min(self.freq_mask, audio.shape[1]) + 1, (1,)).item())
            start = int(torch.randint(0, audio.shape[1] - width + 1, (1,)).item())
            audio[:, start : start + width] = 0.0
        if self.missing_modality_dropout > 0 and torch.rand(1).item() < self.missing_modality_dropout:
            visual = torch.zeros_like(visual)
            visual_mask = torch.zeros_like(visual_mask)
        elif visual.numel() > 0:
            if self.visual_noise_std > 0:
                visual = (visual + torch.randn_like(visual) * self.visual_noise_std).clamp_min(0.0)
            if self.visual_feature_dropout_prob > 0:
                keep = torch.rand(visual.shape[1], device=visual.device) >= self.visual_feature_dropout_prob
                visual = visual * keep.view(1, -1, 1, 1).to(dtype=visual.dtype)
            if self.visual_token_dropout_prob > 0 and visual.shape[0] > 1:
                drop = torch.rand(visual.shape[0], device=visual.device) < self.visual_token_dropout_prob
                visual = visual.clone()
                visual[drop] = 0.0
                visual_mask = visual_mask & ~drop.cpu()
        return audio, visual, visual_mask
