# Model Precision Improvements

Date: 2026-05-25.

## Implemented

- Audio input uses spatial features: log magnitude, IPD cosine/sine, and GCC-PHAT summary features for six microphone pairs.
- Audio backbone is a Conformer stack with local convolution and self-attention.
- Visual branch consumes DINO/RTMPose heatmap cache `[T, 24, 9, 36]` and adds temporal positional encoding.
- Audio-visual fusion uses gated cross-attention with audio as query and visual tokens as key/value.
- Fusion now safely handles partially or fully padded visual masks without NaN attention rows.
- Decoder heads predict activity/class logits, dense energy maps, peak heatmaps, and distance.
- Loss profiles are configurable in `configs/loss_profiles.yaml`: `balanced`, `localization_energy_focused`, `classification_near_zero`, and `classification_frozen_or_near_zero`.
- The formal augmented config uses `localization_energy_focused`, with activity/classification loss downweighted and energy/peak/distance/pearson emphasized.
- Energy BCE now downweights silent frames and easy active-map negatives, reducing pressure toward all-zero maps.
- Pearson loss is gradient-stable and only computed for valid non-degenerate GT maps.
- Postprocessing is region-aware by default and exports component contours/interior samples instead of isolated top-K points.
- Candidate class limiting and minimum instance score reduce false positives from undertrained near-0.5 logits.
- AMP is disabled in the augmented config for stability after detecting overflow-like gradient skips in short full-split training.

## Why These Help DCASE 2026 Task 3

The target is not only classification but spatial acoustic imaging. IPD/GCC features give the network phase/time-difference cues required for localization. Conformer convolution keeps local time-frequency structure while attention covers longer temporal context. Gated cross-attention lets video condition audio tokens without allowing noisy visual evidence to overwrite audio localization.

Dense energy and peak heads support both map rendering quality and object-center extraction. Region-aware export matches the label/evaluation shape better than sparse peaks because GT segmentations are area-like energy blobs.

## Not Fully Enabled Yet

- 90x180 training maps were not enabled; current default remains 45x90 for speed.
- Raw DINO detection and RTMPose person/keypoint arrays are inspected but not yet tokenized as separate person tokens with bbox/keypoint confidence embeddings.
- Full component tracking/temporal smoothing is configurable but left at `0.0` by default to avoid smearing transient events.
- Full-frame raw image augmentation is not used because formal training uses cached visual heatmaps.
- Long full-dataset convergence training was not completed; audio and dense-label caches should be built first.

## Most Likely Bottlenecks

- On-the-fly audio feature extraction and JSON rasterization dominate wall time.
- Undertrained activity logits create many false-positive frame/class candidates.
- Training targets are sparsified from very dense labels; pre-rendered dense targets would preserve more boundary detail and accelerate training.
- The validation loop currently checks deterministic chunks rather than full validation inference metrics for checkpoint selection.
