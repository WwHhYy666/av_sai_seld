# Local Project Audit

Audit date: 2026-05-25, Asia/Shanghai.

## Repository State

`/home/wanghuayang/code/av_seld` initially contained:

- `data/labels_dev`
- `data/mic_dev`
- `model`

The new implementation added:

- `configs`
- Python package `av_seld`
- `docs`
- `experiments`
- `outputs`
- `requirements_extra.txt`

## STARSS23 / DCASE2023 Task 3 Data

Data root:

`/home/wanghuayang/code/AV-SELD/data_dcase2023_task3`

Relevant directories found:

- `mic_dev/dev-train-sony`
- `mic_dev/dev-train-tau`
- `mic_dev/dev-test-sony`
- `mic_dev/dev-test-tau`
- `video_dev/dev-train-sony`
- `video_dev/dev-train-tau`
- `video_dev/dev-test-sony`
- `video_dev/dev-test-tau`
- `features/dino_pose_heatmap_cache/video_dev`
- `features/h5py_dino_pose_heatmap`
- `features/h5py_gdino_pose_heatmap_tokens`

Counts:

- mic wav files: 168
- video mp4 files: 156
- DCASE 2026 label JSON files: 168
- DINO/RTMPose `.npz` visual cache files: 156

Audio inspection examples:

- `fold3_room12_mix001.wav`: 4 channels, 24 kHz, 253.285 s
- `fold3_room21_mix001.wav`: 4 channels, 24 kHz, 89.4 s
- `fold4_room23_mix001.wav`: 4 channels, 24 kHz, 60.7 s

## Missing Video / Cache

There are 12 mic/label sequences without `video_dev` files and without visual cache:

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

Phase 2 changes now exclude these from formal AV training, validation, inference, and evaluation when `data.require_video=true`. Audio-only zero-visual fallback is reserved for a separate ablation and is not used by the formal AV configs.

## Label Structure

Label root:

`/home/wanghuayang/code/av_seld/data/labels_dev`

Split folders and counts:

- `dev-train-sony`: 40
- `dev-train-tau`: 50
- `dev-test-sony`: 30
- `dev-test-tau`: 48

The official development split is preserved by folder name: train uses `dev-train-*`, test uses `dev-test-*`.

Observed JSON schema:

- top-level key: `annotations`
- annotation keys: `metadata_frame_index`, `instance_id`, `category_id`, `segmentation`, `distance`
- `category_id` values are in `[0, 12]`
- `segmentation` is a list of one or more groups, each containing dense or sparse triplets `[x, y, intensity]`
- coordinates follow the 360x180 equirectangular image convention, with `x in [0,359]`, `y in [0,179]`
- intensity is continuous and should be clamped to `[0,1]`
- distance is present in inspected real labels and appears to be centimeter-like scalar values

Example:

- `dev-test-sony/fold4_room23_mix001_std.json`
- 1548 annotations
- max frame index 606
- first annotation: frame 1, instance 0, category 5, distance 205.0
- first segmentation group has 1273 points

The labels can be tens of MB per file, so training code sparsifies points per instance and renders low-resolution targets.

## Frame Extraction

Target frame root:

`/home/wanghuayang/code/av_seld/data/frames_dev`

Initial state: no frame PNGs existed.

Script implemented:

```bash
python -m av_seld.scripts.extract_frames_10fps --config configs/av_conformer.yaml
```

It uses ffmpeg, 10 FPS, `scale=360:180`, and `-start_number 0`. It writes `frame_index_alignment_report.json`.

Debug extraction was run for:

- `dev-test-sony/fold4_room23_mix001`: 608 frames, starts at `_0000.png`, wav-derived expected count 607, label max frame 606
- `dev-train-sony/fold3_room22_mix003`: 695 frames, starts at `_0000.png`, wav-derived expected count 695, label max frame 694

The one-frame difference in the first sequence comes from video/audio duration rounding; the required label frame index is covered.

## Visual Cache

Selected cache root:

`/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache/video_dev`

The `.npz` cache contains:

- `heatmaps`: `[T, 24, 9, 36]`, float16, 10 FPS
- `raw_num_detections`: `[T]`
- `raw_label_ids`: `[T, 64]`
- `raw_scores`: `[T, 64]`
- `raw_bboxes_xyxy_norm`: `[T, 64, 4]`
- `raw_keypoints_xy_norm`: `[T, 64, 17, 2]`
- `raw_keypoint_scores`: `[T, 64, 17]`

Examples:

- `fold3_room12_mix001.npz`: `heatmaps` shape `[2533, 24, 9, 36]`, fps 10
- `fold4_room23_mix001.npz`: `heatmaps` shape `[608, 24, 9, 36]`, fps 10

The current model uses the heatmap tensor as visual tokens. The raw detection/keypoint arrays are preserved for future richer tokenization.

## Baseline Audit

Local baseline:

`/home/wanghuayang/code/DCASE2026_Task3_SAISELD_baseline-main`

Files include `README.md`, `acoustic_features.py`, `augmentation.py`, `evaluate.py`, `lam_model.py`, `model.py`, `run_inference.py`, `train.py`, and `UpLAM.pth`.

Safe ideas reused:

- ffmpeg 10 FPS extraction with `-start_number 0`
- segmentation point rendering and JSON structure
- energy map evaluation using spherical Gaussian rendering
- augmentation caution around image/target synchronization

Avoided:

- UpLAM model and checkpoint as backbone
- Mask R-CNN detection architecture
- hard-coded scratch paths

## Current Caveats

- Full `frames_dev` extraction has not been run for all 156 available videos; debug sequences were extracted.
- The implemented AP50 is an approximate rendered mask IoU proxy, not full COCO mask mAP.
- Audio cache writing is available, while the default training config still computes features on the fly unless adjusted.
- The first implementation prioritizes correctness, trainability, and format compatibility over final challenge accuracy.
