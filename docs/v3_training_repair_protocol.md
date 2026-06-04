# V3 Multi-Peak Training Repair Protocol

## Root Causes Confirmed

1. Training sampled only one random 96-frame chunk per sequence per epoch. The 30-epoch formal run therefore performed only 1170 optimizer updates and never saw most frames.
2. Validation always used frame 0-95 of every sequence. Checkpoint selection and class-collapse diagnostics did not represent the full validation split.
3. STFT features were grouped with `ceil(fine_frames / target_frames)` and zero-padded before grouping. For a typical 96-frame chunk this compressed real audio into early tokens and filled late tokens with artificial silence.
4. The six GCC-PHAT channels stored absolute correlation maxima, which removed the signed lag that carries TDOA direction.
5. The fix2 coordinate-Gaussian head allowed only one coordinate per frame and class. It cannot represent multiple same-class sources or complex energy regions.
6. The fix2 centroid target merged same-class instances into one point, which can place supervision between real sources.
7. The visual coordinate prior averaged all DINO/RTMPose channels into one global coordinate and blended that same point into every sound class.
8. The embedding-only visual branch used global cross-attention over the full chunk, so an audio frame could attend to visual evidence from unrelated times.
9. Visual modality dropout did not suppress the coordinate prior.
10. Dice loss averaged over inactive frame-class maps, so easy all-zero maps dominated the objective.
11. The explicit activity false-positive term ignored fully silent frames.
12. `train.warmup_steps` and `train.validate_every` existed in config but were not applied.
13. Low-resolution evaluation used `sigma_deg` directly as pixels and disabled Gaussian rendering when more than 128 frame-class maps existed.
14. Postprocess peak separation did not treat horizontal equirectangular distance as circular.
15. Visual augmentation changed or dropped dense heatmaps while the cached heatmap embedding remained unchanged, so the two visual paths could receive contradictory evidence.

## Implemented V3 Design

- Multi-chunk training with event-centered crop sampling.
- Full-sequence deterministic validation chunks.
- Full-timeline adaptive audio pooling and signed GCC-PHAT lag features.
- Multi-peak coordinate-basis dense map heads with circular horizontal coordinates and negative output bias.
- Frame-aligned gated visual embedding fusion.
- Learned class-conditioned spatial skip path from DINO/RTMPose heatmaps to energy and peak maps.
- Active-map-only Dice, asymmetric multi-label activity loss, map/activity consistency, and corrected false-positive loss.
- Class-prior activity-head initialization, warmup plus cosine learning-rate schedule, early stopping, and classification-aware checkpoint selection.
- Diagnostics for frame-class F1, class-collapse ratio, spatial dynamics, boundary locking, and visual sensitivity.
- Synchronized first-stage visual inputs by disabling incompatible heatmap-only augmentation while retaining audio augmentation.

Do not resume a fix1/fix2 checkpoint into V3. The audio feature definition and model architecture changed.

## Cache Rebuild

Choose the GPU only for training; cache building can run without a GPU.

```bash
conda run -n openmmlab python -m av_seld.scripts.build_visual_cache \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --source_cache /home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache/video_dev \
  --output_root /home/wanghuayang/code/av_seld/data/visual_cache_v3 \
  --split all --force

conda run -n openmmlab python -m av_seld.scripts.build_audio_cache \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --output_root /home/wanghuayang/code/av_seld/data/audio_cache_v3 \
  --split all --force
```

The sparse label cache does not need rebuilding because V3 changes target rendering after loading sparse points.

## Stage 1: One-Sequence Overfit Gate

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> conda run -n openmmlab python -m av_seld.train \
  --config configs/debug_overfit_multipeak_v3.yaml \
  --run_name debug_overfit_multipeak_v3_gate
```

Proceed only if:

- train loss clearly decreases;
- `raw_frame_class_f1` rises instead of remaining near zero;
- `raw_top_class_collapse` falls below `0.90`;
- `raw_argmax_unique` and x/y standard deviations are non-trivial;
- `raw_boundary_fraction` is not locked near `1.0`;
- `visual_energy_delta_l1` is non-zero and grows above numerical noise.

## Stage 2: Visual Ablation Gate

Run short matched AV and audio-only experiments:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --epochs 5 --max_sequences 12 \
  --run_name v3_short_av

CUDA_VISIBLE_DEVICES=<GPU_ID> conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --epochs 5 --max_sequences 12 \
  --run_name v3_short_audio_only \
  --set model.audio_only=true
```

AV should improve map/peak losses or spatial diagnostics over audio-only. If it does not, inspect `visual_energy_delta_l1` before launching formal training.

## Stage 3: Formal Training

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --run_name av_heatmap_multipeak_v3_formal
```

Use `best_composite.ckpt` first. It includes classification F1 and top-class-collapse penalties in addition to map losses.

## Inference And Evaluation

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> conda run -n openmmlab python -m av_seld.infer \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --checkpoint experiments/<V3_RUN>/best_composite.ckpt \
  --split test \
  --output_dir outputs/<V3_RUN>/pred_json

conda run -n openmmlab python -m av_seld.evaluation.validate_json \
  --pred_dir outputs/<V3_RUN>/pred_json

conda run -n openmmlab python -m av_seld.evaluate \
  --config configs/av_heatmap_multipeak_v3.yaml \
  --pred_dir outputs/<V3_RUN>/pred_json \
  --split test
```

Before accepting the run, inspect `diagnostics.csv` and reject checkpoints with a dominant class ratio near 1.0, near-zero visual sensitivity, or nearly static argmax coordinates.
