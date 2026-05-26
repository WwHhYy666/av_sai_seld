# Usage

## One-Time Inspection

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.scripts.inspect_dataset \
  --config configs/av_conformer_aug.yaml --max_sequences 5
```

## Frame Alignment

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.scripts.extract_frames_10fps \
  --config configs/av_conformer.yaml --dry_run
```

If `frames_dev` is incomplete, run without `--dry_run`.

## Debug Overfit

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.train --config configs/debug_overfit.yaml
```

Use the printed experiment directory for inference:

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.infer \
  --config configs/debug_overfit.yaml \
  --checkpoint experiments/<debug_run>/best_loss.ckpt \
  --split test --num_sequences 1 \
  --output_dir outputs/debug_pred
```

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.evaluation.validate_json --pred_dir outputs/debug_pred
```

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.evaluate \
  --config configs/debug_overfit.yaml \
  --pred_dir outputs/debug_pred --split test
```

## Formal Training

Recommended flow:

```bash
/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.scripts.extract_frames_10fps --config configs/av_conformer.yaml

/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.scripts.build_audio_cache --config configs/av_conformer.yaml

/home/wanghuayang/anaconda3/bin/conda run -n openmmlab \
  python -m av_seld.train \
  --config configs/av_conformer_aug.yaml \
  --loss_profile localization_energy_focused
```

Formal AV training uses `data.require_video=true`, `data.require_visual_cache=true`, the missing-video exclusion list at `data/excluded_missing_video_sequences.txt`, augmentation enabled, and `postprocess.export_mode=contour_region_points`.

The current evaluator implements JSON validity, frame-class precision/recall/F1, rendered-map MSE/MAE/Pearson, approximate AP50 through rendered mask IoU, and distance RDE. It does not claim full pycocotools COCO mAP unless `pycocotools` is installed and a COCO adapter is added later.
