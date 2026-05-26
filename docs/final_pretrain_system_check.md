# Final Pretrain System Check

Date: 2026-05-26, Asia/Shanghai.

## Dataset Filtering

Command:

```bash
conda run -n openmmlab python -m av_seld.scripts.inspect_dataset \
  --config configs/av_heatmap_cached_aug.yaml
```

Result:

- `require_video=true`
- `require_visual_cache=true`
- effective train sequences: 78
- effective test sequences: 78
- excluded train sequences: 12
- excluded test sequences: 0
- missing visual cache sequences: 0
- visual cache root: `data/visual_cache_embedding`

The 12 missing-video sequences are excluded and do not leak into dataloaders.

## Cache Alignment

Command:

```bash
conda run -n openmmlab python -m av_seld.scripts.inspect_cache \
  --config configs/av_heatmap_cached_aug.yaml
```

Result:

- audio cache coverage: 156 / 156
- visual embedding cache coverage: 156 / 156
- sparse label cache coverage: 156 / 156 listed
- missing audio cache: 0
- missing visual cache: 0
- missing label cache: 0
- shape failures: 0
- non-finite failures: 0
- alignment warnings: 89

The warnings are label/visual spans longer than mic wav-derived audio spans. This is now handled intentionally by `data.scan_label_max_frame=true`: training and inference cover label/visual length and pad missing audio-cache tail frames with zeros.

## Config Check

- formal config: `configs/av_heatmap_cached_aug.yaml`
- visual mode: `heatmap_embedding`
- full structured-token cross-attention: disabled
- augmentation: enabled
- loss profile: `localization_energy_focused`
- activity loss weight: 0.05
- energy / dice / peak / Pearson / distance weights: 8.0 / 2.0 / 4.0 / 1.0 / 0.5
- default postprocess: `contour_region_points`

## Smoke Check

Command:

```bash
conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_cached_aug.yaml \
  --loss_profile localization_energy_focused \
  --epochs 1 \
  --max_steps 5 \
  --run_name final_smoke_before_full_train_labelspan
```

Result:

- run: `experiments/20260526_125456_final_smoke_before_full_train_labelspan`
- forward/backward: passed
- dataloader: passed
- visual cache read: `heatmap_embedding=(96,96)`, structured tokens disabled
- non-finite loss: none observed
- latest train loss at step 5: 9.7373
- val loss: 9.5401
- train step time around 0.08 s after startup

The corrected formal config is ready for full training.
