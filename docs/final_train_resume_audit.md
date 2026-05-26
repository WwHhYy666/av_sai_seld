# Final Train Resume Audit

Date: 2026-05-26, Asia/Shanghai.

## Recovered State

- Project root: `/home/wanghuayang/code/av_seld`
- Formal config: `configs/av_heatmap_cached_aug.yaml`
- Existing completed baseline formal run: `experiments/20260526_005058_full_heatmap_cached_energy_focus_final`
- New corrected formal run: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`

## Cache Completeness

- Audio cache: `data/audio_cache`, manifest present, 156 / 156 effective AV sequences covered.
- Visual cache: `data/visual_cache_embedding`, manifest present, 156 / 156 effective AV sequences covered.
- Full visual cache: `data/visual_cache`, manifest present, 156 / 156 effective AV sequences covered.
- Sparse label cache: `data/label_cache_sparse`, manifest present, 156 files listed, no failed builds.
- Missing-video exclusion list: `data/excluded_missing_video_sequences.txt`, 12 sequences.

`inspect_dataset` confirms 78 effective train sequences and 78 effective test sequences. The 12 missing-video sequences are excluded from train and do not enter val/test.

## Formal Config Choice

The formal route is `configs/av_heatmap_cached_aug.yaml`:

- `use_audio_cache=true`
- `use_visual_cache=true`
- `require_video=true`
- `require_visual_cache=true`
- `visual_mode=heatmap_embedding`
- structured object/pose tokens disabled
- augmentation enabled
- `loss_profile=localization_energy_focused`
- `postprocess.export_mode=contour_region_points`

During this resume, `data.scan_label_max_frame` was set to `true`. This is needed because 89 valid AV sequences have label/visual timelines longer than the mic wav-derived audio cache. Training and inference now cover the full label/visual span; missing audio-cache tail frames are zero-padded by the existing loader.

## Existing Training

The recovered baseline formal run completed 30 / 30 epochs:

- Run: `experiments/20260526_005058_full_heatmap_cached_energy_focus_final`
- Best checkpoint: `best_composite.ckpt` at epoch 9 / step 390
- Full eval output: `outputs/20260526_005058_full_heatmap_cached_energy_focus_final`
- Issue: full-split recall is low and IoU/AP50 are zero. A diagnosis was written to `experiments/20260526_005058_full_heatmap_cached_energy_focus_final/training_issue_diagnosis.md`.

The baseline should not be resumed from `last.ckpt`; validation worsened after epoch 9.

## Current Action

A new fix run was launched instead of overwriting or resuming the old run:

- Run: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`
- Reason: cover the complete label/visual span during training/inference.
- Monitor: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/hourly_monitor.md`

## Cleanup

No original data or useful checkpointed experiments were deleted. No-checkpoint, superseded short/failed experiment directories were moved to:

- `experiments/_archived_no_retention_20260526_1250`
