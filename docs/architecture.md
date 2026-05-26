# Architecture

## Motivation

DCASE 2026 Task 3 needs semantic detection, localization, distance estimation, and acoustic image reconstruction on a 360x180 equirectangular canvas. The system therefore predicts dense class-aware acoustic maps and extracts sparse instances from those maps, instead of using the official baseline's Mask R-CNN/UpLAM input stack as the main model.

## Audio Feature Stem

The audio input is 4-channel microphone audio at 24 kHz. Features are aligned to 10 FPS and include:

- per-channel log magnitude spectrograms,
- inter-channel phase difference as cosine/sine for all six microphone pairs,
- compact GCC-PHAT features for all six pairs.

A small 2D CNN compresses the frequency axis and produces one token per 100 ms frame.

## Audio Conformer Encoder

SELD benefits from local time-frequency modeling and longer temporal context. Each Conformer block uses:

- feed-forward module,
- multi-head self-attention,
- depthwise temporal convolution,
- second feed-forward module,
- residual connections and layer normalization.

The convolution module handles local acoustic patterns while self-attention models long events and temporal continuity.

## Visual Token Encoder

The preferred visual input is the existing DINO/RTMPose-derived cache. On this server the usable cache is:

`/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache/video_dev`

Each `.npz` contains `heatmaps` with shape `[T, 24, 9, 36]` at 10 FPS. These occupancy and pose heatmaps are encoded by a small CNN plus optional Transformer encoder. Missing video/cache is represented by zero visual tokens and a false mask.

## Gated Cross-Attention Fusion

Audio tokens query visual tokens through cross-attention. The visual context is then gated:

`fused = audio + sigmoid(MLP([audio, visual_context])) * visual_context`

This makes visual evidence helpful for speech, footsteps, laughter, clapping, and object-related classes, while keeping the model stable for audio-only sequences.

## Decoder and Heads

The temporal decoder is a Transformer encoder over fused 10 FPS tokens. It predicts:

- class activity logits `[B,T,13]`,
- dense class energy logits `[B,T,13,H,W]`,
- peak heatmap logits `[B,T,13,H,W]`,
- distance maps `[B,T,13,H,W]`.

Default training resolution is `45x90`; debug uses `18x36`. Inference upsamples to the required `180x360`.

## JSON Export

Postprocessing thresholds energy and peak maps per frame and class, extracts connected components, keeps the top-K high-energy points per component, and writes:

```json
{
  "annotations": [
    {
      "metadata_frame_index": 0,
      "category_id": 1,
      "score": 0.73,
      "distance": 120.0,
      "segmentation": [[[x, y, intensity]]]
    }
  ]
}
```

Scores combine class activity, component energy, and peak confidence, so they are non-constant and useful for ranking.

## Difference From Baseline

The public baseline fuses RGB frames and UpLAM acoustic maps into a modified Mask R-CNN. This project keeps the useful baseline ideas, including 10 FPS frame alignment, JSON formatting, rendered energy-map evaluation, and safe augmentation concepts, but replaces the backbone with an audio Conformer, visual heatmap/token encoder, gated cross-attention fusion, dense semantic acoustic maps, and component-based instance export.

## References

- SELDnet and later DCASE SELD systems for joint event detection/localization.
- Conformer for local convolution plus global attention in audio sequence modeling.
- STARSS23/DCASE audio-visual SELD data organization.
- DINO/DINOv2 semantic visual representations.
- RTMPose human pose features.
- DCASE 2026 Task 3 baseline for data format, frame extraction, JSON writer, and rendered-map evaluation ideas.
