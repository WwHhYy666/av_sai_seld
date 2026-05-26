# Final Training Report

Date: 2026-05-26, Asia/Shanghai.

## Current Status

The first corrected formal training run has completed normally.

- Run: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`
- Config: `configs/av_heatmap_cached_aug.yaml`
- Loss profile: `localization_energy_focused`
- Requested epochs: 30
- Completed epochs: 30
- Final epoch/step: epoch 29 / step 1170
- Training time: 2075.7 seconds
- Peak GPU memory reported by trainer: 1747.9 MB
- Metrics rows: 1170 train rows + 30 validation rows

No `NaN`, `Inf`, `Traceback`, `ERROR`, or warning lines were found in `train.log` or `metrics.csv`.

## Configuration Confirmed From Train Log

- `require_video = True`
- `require_visual_cache = True`
- Effective train sequences: 78
- Effective val/test sequences: 78
- Visual sample shape: `heatmap=(96, 24, 9, 36)`, `heatmap_embedding=(96, 96)`, `tokens=(96, 0, 12)`
- Structured visual tokens were disabled for this run; the heatmap embedding path was active.
- Resolved postprocess export mode: `contour_region_points`

## Training Curve Summary

Validation loss improved quickly through epoch 8, then gradually worsened while train loss continued to decrease. This is an overfitting / oversmoothing signal, not a crash.

| checkpoint point | epoch | step | val loss | val energy | val peak | val Pearson loss | val distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first val | 0 | 39 | 7.453372 | 0.525805 | 0.078980 | 0.869653 | 0.084789 |
| best loss/energy/Pearson/composite | 8 | 351 | 5.014610 | 0.272223 | 0.001458 | 0.805496 | 0.037410 |
| final val | 29 | 1170 | 5.203791 | 0.296301 | 0.000187 | 0.813640 | 0.028879 |

The final checkpoint has better validation distance and peak loss, but worse total loss, energy, and Pearson loss than the epoch 8 optimum. For formal inference, prefer the epoch 8 checkpoint family.

## Checkpoint Recommendation

Use:

- `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/best_composite.ckpt`

This file has checkpoint metadata `epoch=9`, `step=351`; the metric row corresponds to zero-indexed validation epoch 8. The following checkpoint files all point to the same metric optimum:

- `best_composite.ckpt`
- `best_loss.ckpt`
- `best_energy.ckpt`
- `best_pearson.ckpt`
- `best_total_loss.ckpt`

Do not use `last.ckpt` as the first formal evaluation checkpoint unless a later ablation specifically wants the final-epoch model.

## Monitor Diagnosis

`hourly_monitor.md` marked the run as completed and generated `training_issue_diagnosis.md` because recent validation loss and energy trended upward. The recommended intervention is checkpoint selection, not resuming this run beyond epoch 30.

## Baseline Completed Metrics

Recovered baseline full test metrics from the earlier completed run:

| metric | value |
| --- | ---: |
| precision | 0.999257 |
| recall | 0.060807 |
| F1 | 0.114639 |
| energy MSE | 0.001560 |
| energy MAE | 0.003848 |
| Pearson r | -0.002405 |
| mean IoU | 0.000000 |
| AP50 | 0.000000 |
| localization error | 104.485370 deg |
| distance RDE | 0.350564 |

These values are retained only as the pre-fix comparison point. The corrected label-span run has not yet been formally inferred/evaluated.

## Next Evaluation Commands

Run formal inference and evaluation from the recommended checkpoint:

```bash
conda run -n openmmlab python -m av_seld.infer \
  --config configs/av_heatmap_cached_aug.yaml \
  --checkpoint experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/best_composite.ckpt \
  --split test \
  --output_dir outputs/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/pred_json \
  --postprocess.export_mode contour_region_points

conda run -n openmmlab python -m av_seld.evaluation.validate_json \
  --pred_dir outputs/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/pred_json

conda run -n openmmlab python -m av_seld.evaluate \
  --config configs/av_heatmap_cached_aug.yaml \
  --pred_dir outputs/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/pred_json \
  --split test
```
