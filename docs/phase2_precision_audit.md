# Phase 2 Precision Audit

Audit date: 2026-05-25, Asia/Shanghai.

## Data Inventory

Command run:

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.scripts.inspect_dataset --config configs/av_conformer_aug.yaml
```

Observed inventory:

- `mic_dev`: 168 wav sequences.
- `video_dev`: 156 mp4 sequences.
- `labels_dev`: 168 JSON sequences.
- DINO/RTMPose heatmap cache: 156 `.npz` files at `/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache/video_dev`.
- Effective AV train sequences after filtering: 78.
- Effective AV test sequences after filtering: 78.

Label JSONs use top-level `annotations`; each annotation has `metadata_frame_index`, `instance_id`, `category_id`, `segmentation`, and usually `distance`. Segmentation points are `[x, y, intensity]` on the 360x180 equirectangular canvas and intensities are clamped to `[0, 1]` by the loader.

`data/frames_dev` exists and contains extracted 10 FPS, 360x180 PNG frames starting at `0000` for two debug sequences only. Full frame extraction has not been run. Formal AV training in this code path uses the 10 FPS visual cache rather than raw frames, so `data.require_frames=false`; `data.require_video=true` and `data.require_visual_cache=true` are enforced.

## Missing Video Exclusion

The 12 missing-video sequences are:

- `dev-train-sony/fold3_room21_mix001`
- `dev-train-sony/fold3_room21_mix002`
- `dev-train-sony/fold3_room21_mix003`
- `dev-train-sony/fold3_room21_mix004`
- `dev-train-sony/fold3_room21_mix005`
- `dev-train-sony/fold3_room21_mix006`
- `dev-train-sony/fold3_room21_mix007`
- `dev-train-sony/fold3_room21_mix008`
- `dev-train-sony/fold3_room21_mix009`
- `dev-train-sony/fold3_room21_mix010`
- `dev-train-sony/fold3_room21_mix011`
- `dev-train-sony/fold3_room21_mix012`

They are written to `data/excluded_missing_video_sequences.txt` and `docs/excluded_missing_video_sequences.md`. `discover_sequences()` loads that file by default. When `data.require_video=true`, Dataset, inference, and evaluation assert that excluded keys do not leak into active records. Training logs now print the exclusion count, every excluded sequence, and the effective train/test sequence counts.

## Model And Feature Audit

Audio features contain spatial information: four-channel log magnitude, IPD cosine/sine for six mic pairs, and compact GCC-PHAT features. They are aggregated to 10 FPS and shaped as `[T, n_mels, 22]`.

The model is an AV Conformer:

- `AudioFeatureStem` consumes the 22-channel audio features.
- Conformer blocks include feed-forward, self-attention, and depthwise convolution modules.
- Visual cache heatmaps `[T, 24, 9, 36]` encode DINO/RTMPose semantic and pose evidence.
- Visual tokens receive temporal positional encoding and enter a gated cross-attention fusion module.
- Dense heads predict activity, energy map, peak heatmap, and distance.

Fixes made during this phase:

- Gated cross-attention now handles per-sample all-masked visual rows without producing NaNs.
- Visual tokens are re-masked after temporal positional encoding/temporal encoder.
- Pearson loss was made gradient-stable with `sqrt(sum + eps)` and low-variance target filtering.
- Energy loss now downweights silent negative maps so dense energy supervision is not dominated by easy all-zero pixels.
- AMP is disabled in the formal augmented config because short full-split training showed overflow-like non-finite gradient skips with AMP enabled.

## Energy Map And Labels

GT segmentation is rasterized from region points into low-resolution dense maps, not only center points. The current default training map is 45x90 for memory/speed. It upsamples to 180x360 at inference before postprocessing. Distance loss is masked by `distance_mask`.

Known limitation: label rasterization still sparsifies very dense JSON segmentations per instance before rendering to control memory. This is correct enough for training but can lose some boundary detail; a pre-rendered dense target cache would be better.

## Postprocess Audit

The original first-pass implementation had a top-K-style export mode and could export only sparse peak points. This is unsafe for DCASE Task 3 because GT energy regions are blob-like areas, and baseline-style rendering of only sparse points yields poor mask/map overlap.

Implemented region-aware export:

- `topk_points_only`: ablation only.
- `contour_region_points`: default formal mode, exports peak, boundary samples, and high-energy interior points from connected components.
- `convex_hull_region`: dependency-light boundary/interior approximation.
- `gaussian_blob_region`: fixed-radius region around each peak.

Additional fixes:

- Candidate regions come from dense energy + peak maps at 180x360.
- Connected components are split by local maxima when multiple peaks share one region.
- Activity no longer hard-drops high-energy classes; it participates in candidate score and instance score.
- Per-frame class candidate limits and minimum instance score avoid every class being exported when an undertrained model outputs near-0.5 maps.
- Scores combine activity, point peak energy, and component score, so validation confirms score variance is non-zero.

## Training And Evaluation Run

Main short full-split run:

- Config: `configs/short_full_train.yaml` over `configs/av_conformer_aug.yaml`.
- Loss profile: `localization_energy_focused`.
- Effective train pool: 78 sequences.
- Effective validation/test pool sampled during training: 3 sequences.
- Steps completed: 6 short-training steps, one validation pass.
- Batch size: 2.
- Chunk frames: 64.
- Learning rate: `1e-4`.
- AMP: false.
- Peak GPU memory: 1429.4 MB on NVIDIA GeForce RTX 3090.
- Training time: 328.4 s.
- Best checkpoint: `experiments/20260525_100105_short_full_train/best.ckpt`.

This is a short training run, not a completed formal convergence run. Full all-epoch training was not completed because on-the-fly audio feature extraction and large JSON label rendering dominate wall time. The first production bottleneck is to build audio and dense-label caches before long training.

## Evaluation Results

Evaluation was run on one test sequence, `fold4_room23_mix001`, to validate the full inference/evaluation path.

Main contour output:

- Prediction JSON: `outputs/20260525_100105_short_full_train/pred_json/fold4_room23_mix001.json`
- Eval summary: `outputs/20260525_100105_short_full_train/eval_summary.json`
- Render debug: `outputs/20260525_100105_short_full_train/render_debug/`

Overall metrics for contour region export:

| metric | value |
| --- | ---: |
| precision | 0.1569 |
| recall | 0.2560 |
| F1 | 0.1946 |
| MSE | 0.2951 |
| MAE | 0.3445 |
| Pearson r | -0.2005 |
| mean IoU | 0.00277 |
| AP50 | 0.0000 |
| localization error | 84.76 deg |
| distance RDE | 0.0482 |

The metrics are poor because the model is only short-trained. They are useful as a correctness baseline for the repaired data/filter/postprocess/evaluation path, not as a competitive DCASE result.

## Postprocess Ablation

Same checkpoint, same one test sequence:

| export mode | MSE | MAE | Pearson r | mean IoU | loc err deg |
| --- | ---: | ---: | ---: | ---: | ---: |
| `topk_points_only` | 0.2118 | 0.2475 | -0.1790 | 0.00084 | 84.99 |
| `contour_region_points` | 0.2951 | 0.3445 | -0.2005 | 0.00277 | 84.76 |
| `gaussian_blob_region` | 0.1285 | 0.1346 | -0.1238 | 0.00028 | 84.76 |

Contour export increases rendered overlap area relative to top-K-only. Gaussian blob lowers MSE/MAE for this undertrained checkpoint by producing smoother, less component-dependent blobs, but it has worse IoU. With a trained model, `contour_region_points` remains the default because it follows the predicted dense region rather than imposing a fixed radius.

## Loss And Augmentation Ablation

Lightweight debug runs on one train/one validation sequence, 3 steps each:

| run | profile / aug | val loss |
| --- | --- | ---: |
| `experiments/20260525_102002_debug_overfit` | balanced, aug on | 5.9718 |
| `experiments/20260525_095749_debug_overfit` | localization_energy_focused, aug on, 6 steps | 9.8065 |
| `experiments/20260525_102029_debug_overfit` | classification_near_zero, aug on | 11.2907 |
| `experiments/20260525_102058_debug_overfit` | localization_energy_focused, aug off | 9.9137 |

These losses have different weighting scales, so they are not directly comparable as accuracy metrics. They confirm that all loss profiles train without NaNs and that augmentation toggling is recorded and functional.

## Remaining Risks

- Full official convergence training was not completed.
- Evaluation was run on one test sequence for this phase; full 78-sequence inference/evaluation needs caches first.
- The current model still produces too many false-positive active classes when undertrained.
- Label rendering and evaluation are approximate; AP50 is a rendered-mask proxy, not official COCO mAP.
