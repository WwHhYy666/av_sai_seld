from __future__ import annotations

import torch

from av_seld.data.audio_features import waveform_to_features
from av_seld.models import build_model
from av_seld.models.losses import SAILoss
from av_seld.train import diagnose_raw_predictions


def main() -> None:
    cfg = {
        "num_classes": 13,
        "visual": {
            "enabled": True,
            "heatmap_channels": 24,
            "heatmap_embedding_dim": 192,
            "use_heatmap_embedding": True,
            "use_structured_tokens": False,
        },
        "model": {
            "d_model": 48,
            "audio_in_channels": 22,
            "conformer_layers": 1,
            "decoder_layers": 1,
            "visual_layers": 0,
            "heads": 6,
            "ff_mult": 2,
            "conv_kernel": 5,
            "dropout": 0.0,
            "map_height": 9,
            "map_width": 18,
            "map_head": "basis",
            "map_rank": 16,
            "energy_logit_bias": -3.5,
            "peak_logit_bias": -4.5,
            "use_aligned_visual_fusion": True,
            "use_global_visual_attention": False,
            "use_visual_spatial_prior": True,
            "use_aligned_visual_prior": False,
        },
        "loss": {
            "activity_asymmetric": True,
            "activity": 2.0,
            "activity_fp": 0.2,
            "map_activity": 1.0,
            "energy": 4.0,
            "energy_ce": 0.5,
            "inactive_energy": 0.05,
            "dice": 1.0,
            "peak": 0.5,
            "peak_ce": 0.5,
            "distance": 0.2,
            "centroid": 0.0,
            "coord_dynamics": 0.0,
            "pearson": 0.5,
            "smoothness": 0.005,
            "energy_positive_weight": 20.0,
            "energy_active_negative_weight": 0.08,
            "energy_silent_weight": 0.005,
        },
    }
    b, t, h, w = 1, 4, 9, 18
    model = build_model(cfg)
    audio = torch.randn(b, t, 16, 22)
    visual = torch.rand(b, t, 24, 9, 36)
    mask = torch.ones(b, t, dtype=torch.bool)
    embedding = torch.rand(b, t, 192)
    visual_tokens = torch.zeros(b, t, 0, 12)
    visual_token_mask = torch.zeros(b, t, 0, dtype=torch.bool)
    energy = torch.zeros(b, t, 13, h, w)
    peak = torch.zeros_like(energy)
    activity = torch.zeros(b, t, 13)
    energy[0, :, 2, 3, 4] = 1.0
    energy[0, :, 2, 6, 13] = 0.8
    peak[0, :, 2, 3, 4] = 1.0
    peak[0, :, 2, 6, 13] = 1.0
    activity[0, :, 2] = 1.0
    batch = {
        "activity": activity,
        "energy": energy,
        "peak": peak,
        "distance": torch.zeros_like(energy),
        "distance_mask": torch.zeros_like(energy),
        "centroid": torch.zeros(b, t, 13, 2),
        "centroid_mask": torch.zeros(b, t, 13),
    }
    criterion = SAILoss(cfg, torch.ones(13))
    output = model(audio, visual, mask, visual_tokens, visual_token_mask, embedding)
    loss, _ = criterion(output, batch)
    loss.backward()
    assert output["energy_logits"].shape == energy.shape
    assert output["visual_energy_logits"].shape == energy.shape
    assert output["visual_peak_logits"].shape == energy.shape
    assert torch.isfinite(loss)
    assert model.audio_stem.net[0].weight.grad is not None
    assert model.aligned_visual_fusion.visual_proj[1].weight.grad is not None
    assert model.visual_energy_adapter.class_map.weight.grad is not None
    assert model.visual_peak_adapter.class_map.weight.grad is not None

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    initial_loss = float(loss.detach())
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        output = model(audio, visual, mask, visual_tokens, visual_token_mask, embedding)
        train_loss, _ = criterion(output, batch)
        train_loss.backward()
        optimizer.step()
    assert float(train_loss.detach()) < initial_loss
    diagnostic_batch = {
        "audio": audio,
        "visual": visual,
        "visual_mask": mask,
        "visual_tokens": visual_tokens,
        "visual_token_mask": visual_token_mask,
        "visual_token_confidence": torch.zeros(b, t, 0),
        "heatmap_embedding": embedding,
        "frame_indices": torch.arange(t).view(1, t),
        **batch,
    }
    diagnostic = diagnose_raw_predictions(model, [diagnostic_batch], torch.device("cpu"), max_batches=1)
    assert "raw_frame_class_f1" in diagnostic
    assert "visual_energy_delta_l1" in diagnostic

    waveform = torch.randn(4, 24000)
    feature = waveform_to_features(waveform, target_frames=10)
    assert feature.shape == (10, 64, 22)
    assert torch.isfinite(feature).all()
    assert float(feature[..., 16:].min()) >= -1.0
    assert float(feature[..., 16:].max()) <= 1.0
    print(f"v3 contracts passed; loss={initial_loss:.4f}->{float(train_loss.detach()):.4f}")


if __name__ == "__main__":
    main()
