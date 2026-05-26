# Training Readiness Diagnosis

Date: 2026-05-26, Asia/Shanghai.

## Decision

The system is ready for formal heatmap-embedding cached AV training with
`configs/av_heatmap_cached_aug.yaml`.

The current poor end-to-end metrics are more likely caused by insufficient
training than by a hard pipeline failure. There are still modeling and target
quality limits, but the overfit and short full-data diagnostics show the
training objective is learnable and the cache/dataloader path is functioning.

## Overfit Sanity Check

Run inspected:

- `experiments/20260525_163436_debug_overfit_final_resume_clean`
- Config family: `configs/debug_overfit_cached.yaml`
- Effective train sequences: 1
- Effective val/test sequences: 1
- Visual mode: `heatmap_embedding`
- Audio cache: enabled
- Visual cache: `data/visual_cache_embedding`
- Augmentation: disabled
- Epochs: 30
- Checkpoint: `best_composite.ckpt`

Trend:

- Initial train loss: 9.8793
- Final train loss: 8.3116
- Initial val loss: 10.0305
- Final val loss: 8.7794
- Val energy loss: 0.7661 to 0.6574
- Val peak loss: 0.2325 to 0.1385
- Val distance loss: 0.0787 to 0.0816
- Val Pearson loss: about 0.8996 to 0.8977

Interpretation:

The one-sequence run does learn energy and peak targets. It is not a dramatic
memorization result, but it rules out the most serious failures such as all-zero
targets, non-finite fusion, broken cache loading, or a fully disconnected visual
path.

## Short Full-Data Diagnostic

Best diagnostic run inspected:

- `experiments/20260525_214632_short_heatmap_cached_final_diagnostic_v3`
- Config: `configs/av_heatmap_cached_aug.yaml`
- Loss profile: `localization_energy_focused`
- Effective train sequences: 78
- Effective val/test sequences: 78
- Excluded missing-video sequences: 12
- Audio cache: enabled
- Visual cache: `data/visual_cache_embedding`
- Visual mode: `heatmap_embedding`
- Augmentation: enabled
- Epochs: 3
- Checkpoint: `best_composite.ckpt`

Validation trend:

| epoch | val loss | val energy | val peak | val Pearson loss | val distance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.4377 | 0.5244 | 0.0780 | 0.8696 | 0.0846 |
| 1 | 6.2020 | 0.3985 | 0.0272 | 0.8570 | 0.0690 |
| 2 | 5.6148 | 0.3350 | 0.0128 | 0.8427 | 0.0597 |

Training trend:

- Step 1 loss: 9.9971
- Final epoch 2 train losses are mostly around 5.55 to 6.37.
- Energy and peak losses drop strongly.
- No NaN/Inf failures are present in the reviewed logs.

Throughput:

- Warmup step is slower.
- Later train steps are commonly around 0.13 to 0.22 seconds.
- Full validation per epoch dominates epoch time, around 69 to 86 seconds.

Interpretation:

The full-data cached AV configuration is training and validating in the right
direction. The prior 6-step smoke metrics are therefore best interpreted as
undertraining plus undertrained postprocess behavior, not as proof that the
system is capped at poor performance.

## Remaining Risks Before And During Formal Training

- Validation during training is loss-based, not the full JSON evaluation metric.
- 45x90 training maps may limit final mask boundary quality after 180x360
  upsampling.
- Sparse label caches preserve many region points, but not full dense masks.
- Direct augmentation of the heatmap embedding is not yet implemented; current
  visual dropout mostly acts through visual masks.
- Activity logits may still produce false positives until longer training and
  threshold tuning are done.

## Action

Proceed with 30 epoch formal training:

```bash
conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_cached_aug.yaml \
  --loss_profile localization_energy_focused \
  --epochs 30 \
  --run_name full_heatmap_cached_energy_focus_final
```

Use `best_composite.ckpt` first for inference unless validation metrics make
`best_energy.ckpt` or `best_pearson.ckpt` clearly better.

