# Final Training Launch Report

Date: 2026-05-26, Asia/Shanghai.

## Active Formal Run

- Run directory: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`
- Config: `configs/av_heatmap_cached_aug.yaml`
- Loss profile: `localization_energy_focused`
- Epochs: 30
- GPU binding: `CUDA_VISIBLE_DEVICES=0`
- Launch mode: tmux
- Training tmux session: `av_seld_full_train_fix1`
- Monitor tmux session: `av_seld_full_train_fix1_monitor`

Training command:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n openmmlab python -m av_seld.train \
  --config configs/av_heatmap_cached_aug.yaml \
  --loss_profile localization_energy_focused \
  --epochs 30 \
  --run_name full_heatmap_cached_energy_focus_fix1_labelspan
```

## Process And Logs

- Training process group observed: `python -m av_seld.train ... full_heatmap_cached_energy_focus_fix1_labelspan`
- Training tmux tee log: `tmux_av_seld_full_train_fix1_20260526_125809.log`
- Run log: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/train.log`
- Metrics CSV: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/metrics.csv`
- Resolved config: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/config_resolved.yaml`

Checkpoint policy:

- `last.ckpt`
- `best_total_loss.ckpt`
- `best_energy.ckpt`
- `best_pearson.ckpt`
- `best_composite.ckpt`
- compatibility aliases: `best.ckpt`, `best_loss.ckpt`, `best_map.ckpt`

## Monitor

Monitor command:

```bash
conda run -n openmmlab python -m av_seld.scripts.monitor_training \
  --run_dir experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan \
  --config configs/av_heatmap_cached_aug.yaml \
  --interval_seconds 3600 \
  --max_hours 24 \
  --auto_diagnose true
```

Monitor outputs:

- `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/hourly_monitor.md`
- `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/hourly_monitor.json`
- monitor tee log: `tmux_av_seld_monitor_fix1_20260526_125822.log`

## Status At Launch Verification

- training state: running
- current progress at 2026-05-26 12:59:48: epoch 1 / step 78
- latest train loss: 6.6399
- latest validation loss: 7.4534 at epoch 0
- recent train loss trend: down
- monitor warnings: none

## Completion Update

The run completed at 2026-05-26 13:32:47.

- final progress: epoch 29 / step 1170
- training time: 2075.7 seconds
- peak GPU memory reported by trainer: 1747.9 MB
- best validation loss: 5.0146
- preferred checkpoint for inference: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/best_composite.ckpt`
- `last.ckpt` exists but is not the preferred formal evaluation checkpoint because validation loss and energy worsened after epoch 8.

Attach and view:

```bash
tmux attach -t av_seld_full_train_fix1
tail -f experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/train.log
tail -f experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/hourly_monitor.md
```
