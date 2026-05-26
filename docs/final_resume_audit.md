# Final Resume Audit

Date: 2026-05-26, Asia/Shanghai.

## Scope

This audit resumes the existing AV-SELD / SAI-SELD project in
`/home/wanghuayang/code/av_seld` without prior conversation context. The goal is
to identify the current runnable system state, cache coverage, usable
checkpoints, and the safest path for final DCASE 2026 Task 3 style training and
evaluation.

## Repository State

The project already contains an end-to-end system:

- `av_seld/`: dataset discovery, audio feature extraction, visual cache loading,
  Conformer AV model, fusion, dense energy/peak/distance heads, inference,
  JSON validation, and approximate evaluation.
- `configs/`: audio-only, AV cached, heatmap-only, heatmap-embedding, structured
  token, debug overfit, short diagnostic, and loss-profile configs.
- `docs/`: previous precision, cache, and missing-video audits.
- `data/`: labels, sparse label cache, audio cache, visual cache, visual
  embedding cache, and the missing-video exclusion list.
- `experiments/`: smoke, overfit, cached diagnostic, heatmap diagnostic, and
  checkpointed runs.
- `outputs/`: prior prediction JSON, evaluation summaries, render debug, and
  postprocess ablations.

## Existing Documents

Present and reviewed:

- `docs/phase2_precision_audit.md`
- `docs/model_precision_improvements.md`
- `docs/dino_pose_cache_audit.md`
- `docs/visual_cache_build_report.md`
- `docs/audio_cache_build_report.md`
- `docs/excluded_missing_video_sequences.md`

Previously requested but absent before this resume:

- `docs/final_resume_audit.md`
- `docs/cache_and_dataloader_audit.md`
- `docs/training_readiness_diagnosis.md`
- `docs/final_training_report.md`
- `docs/resume_after_disconnect_report.md`
- `docs/training_bottleneck_and_solution.md`

## Configurations

Key configs found:

- `configs/av_heatmap_cached_aug.yaml`: current best formal training config.
  It uses audio cache, visual embedding cache, sparse label cache,
  `require_video=true`, `require_visual_cache=true`, augmentation enabled,
  `visual_mode=heatmap_embedding`, AMP disabled, batch size 2, 30 epochs, and
  `localization_energy_focused`.
- `configs/av_heatmap_only_cached.yaml`: heatmap-only config that keeps the
  heatmap encoder enabled and disables structured tokens.
- `configs/av_structured_tokens_cached.yaml`: full structured-token ablation.
  It enables heatmap encoder, heatmap embedding, object tokens, and pose tokens.
- `configs/debug_overfit_cached.yaml`: cached one-sequence overfit config.
- `configs/loss_profiles.yaml`: includes `localization_energy_focused`,
  `classification_near_zero`, and related profiles.

The current best continuation path is `configs/av_heatmap_cached_aug.yaml`,
because it uses compact heatmap embeddings instead of full per-frame structured
tokens.

## Cache Status

Audio cache:

- Root: `data/audio_cache`
- Manifest: `data/audio_cache/manifest.json`
- Effective AV sequences covered: 156
- Feature shape: `[T, 64, 22]`
- FPS: 10
- Feature type: `logmag_ipd_gccphat`
- Sample finite checks passed for float tensors.

Visual cache:

- Full cache root: `data/visual_cache`
- Manifest: `data/visual_cache/manifest.json`
- Effective AV sequences covered: 156
- Tensor shapes: `heatmaps [T,24,9,36]`, `heatmap_embedding [T,96]`,
  `visual_tokens [T,26,12]`
- Sample finite checks passed.

Visual embedding cache:

- Root: `data/visual_cache_embedding`
- Manifest: `data/visual_cache_embedding/manifest.json`
- Cache type: heatmap embedding only
- Effective AV sequences covered: 156
- Tensor shape: `heatmap_embedding [T,96]`
- Sample finite checks passed.

Sparse label cache:

- Root: `data/label_cache_sparse`
- Manifest: `data/label_cache_sparse/manifest.json`
- Effective AV sequences covered: 156
- Max points per instance: 384
- Sample finite checks passed for points and distances.

## Missing-Video Filtering

The repository records 12 missing-video sequences in:

- `data/excluded_missing_video_sequences.txt`
- `docs/excluded_missing_video_sequences.md`

`python -m av_seld.scripts.inspect_dataset --config configs/av_heatmap_cached_aug.yaml`
confirmed:

- Total audio sequences: 168
- Total video sequences: 156
- Total label sequences: 168
- Missing-video sequences: 12
- Missing visual cache sequences: 0
- Effective train sequences: 78
- Effective test sequences: 78
- Excluded train sequences: 12
- Excluded test sequences: 0
- Visual cache root: `data/visual_cache_embedding`

No missing-video sequence leaks into the active train/test records when
`require_video=true`.

## Existing Experiments And Checkpoints

Most relevant existing runs:

- `experiments/20260525_100105_short_full_train`: 6-step short run with full
  inference/evaluation smoke path.
- `experiments/20260525_163436_debug_overfit_final_resume_clean`: cached
  one-sequence overfit sanity run, completed 30 epochs and saved
  `best_composite.ckpt`.
- `experiments/20260525_214632_short_heatmap_cached_final_diagnostic_v3`: 3
  epoch heatmap-embedding full-data diagnostic, completed and saved
  `best_composite.ckpt`, `best_energy.ckpt`, `best_pearson.ckpt`, and
  `last.ckpt`.

Latest usable checkpoint before formal training:

- `experiments/20260525_214632_short_heatmap_cached_final_diagnostic_v3/best_composite.ckpt`

Latest diagnostic validation trend:

- Epoch 0 val loss: 7.4377, val energy: 0.5244, val peak: 0.0780,
  val Pearson loss: 0.8696
- Epoch 1 val loss: 6.2020, val energy: 0.3985, val peak: 0.0272,
  val Pearson loss: 0.8570
- Epoch 2 val loss: 5.6148, val energy: 0.3350, val peak: 0.0128,
  val Pearson loss: 0.8427

The trend is strong enough to justify final training.

## Previous Baseline Metric

The 6-step smoke evaluation from `outputs/20260525_100105_short_full_train` on
one test sequence reported:

- F1: 0.1946
- Precision: 0.1569
- Recall: 0.2560
- MSE: 0.2951
- MAE: 0.3445
- Pearson r: -0.2005
- Mean IoU: 0.00277
- AP50: 0.0000
- Localization error: 84.76 deg
- Distance RDE: 0.0482

These metrics verify the pipeline only; they are not a convergence result.

## Current Best Continuation Path

Use `configs/av_heatmap_cached_aug.yaml` with:

- `loss_profile=localization_energy_focused`
- `use_audio_cache=true`
- `use_visual_cache=true`
- `visual_mode=heatmap_embedding`
- `require_video=true`
- `require_visual_cache=true`
- augmentation enabled
- region-aware `contour_region_points` export by default

The full structured-token config should remain an ablation because it loads much
larger sequence files and creates approximately `T x 26` visual tokens for
cross-attention.

## Remaining Training Details To Watch

- Validation is still one deterministic chunk per sequence during training, not
  full sequence inference metrics.
- Training targets are 45x90 maps, then inference upsamples to 180x360.
- Sparse label cache preserves region points, but boundary fidelity is still
  limited by `max_points_per_instance=384`.
- Heatmap embedding augmentation is indirect through visual mask dropout; direct
  embedding dropout/noise would be a good next refinement.
- Formal checkpoint selection should prefer `best_composite.ckpt`,
  `best_energy.ckpt`, or `best_pearson.ckpt`, not only total loss.

## Final Resume Outcome

After this audit, a new formal heatmap-embedding run was completed:

- `experiments/20260526_005058_full_heatmap_cached_energy_focus_final`
- Completed 30/30 epochs.
- Best checkpoint: `best_composite.ckpt` at epoch 9 / step 390.
- Formal contour prediction output:
  `outputs/20260526_005058_full_heatmap_cached_energy_focus_final/pred_json`
- Formal evaluation summary:
  `outputs/20260526_005058_full_heatmap_cached_energy_focus_final/eval_summary.json`
- Final report:
  `docs/final_training_report.md`
