# Inference Pipeline Check Before Demo

Date: 2026-05-26

## Checkpoint And Config

The checkpoint priority list resolves to:

`experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan/best_composite.ckpt`

Checkpoint metadata:

- epoch: 9
- step: 351
- val_loss: 5.014610
- val_energy: 0.272223
- val_pearson_loss: 0.805496
- val_distance: 0.037410

The checkpoint was loaded with `config_resolved.yaml`. A strict state-dict compatibility check found:

- missing keys: 0
- unexpected keys: 0

So no weights were skipped.

## Data And Cache Checks

Global cache state from the existing inspection reports:

- audio cache coverage: 156 / 156 effective AV sequences
- visual embedding cache coverage: 156 / 156 effective AV sequences
- sparse label cache listed: 156 / 156
- missing visual cache sequences: 0
- excluded missing-video sequences: 12 train Sony sequences

The selected demo sequence is:

`dev-test-sony/fold4_room23_mix001`

Asset check:

| item | result |
| --- | --- |
| mic wav | exists, 4 channels, 24000 Hz, 60.7 s |
| video mp4 | exists, 1920x960, 29.97 fps, 1821 frames |
| frames_dev | exists, 608 PNG frames, starts at frame 0000 |
| audio cache | exists, shape `(607, 64, 22)`, float16 |
| visual cache | exists, heatmap embedding shape `(608, 96)`, float16 |
| visual cache fps | 10.0 |

The one-frame visual/audio length difference is expected for this sequence: the mic-derived 10 FPS audio length is 607 frames, while the visual embedding cache has 608 frames. The inference loader pads/truncates by requested chunk and uses masks, so the first 20 seconds used in the demo are aligned.

## Model Inference

The new demo script runs a sequence-only inference path:

`python -m av_seld.scripts.make_av_seld_demo`

For `fold4_room23_mix001`, it generated:

`outputs/demo_full_training_fix1/fold4_room23_mix001/pred_json/fold4_room23_mix001.json`

JSON validation passed:

- num files: 1
- valid: true
- annotations: 607
- score std: 0.000855

The current output is technically valid and non-empty, but semantically weak:

- predicted categories: only category `5`
- one annotation is exported for almost every frame
- score mean in the 0-20 s demo clip: 0.408928
- score std in the 0-20 s demo clip: 0.000802

This is not an empty-prediction failure, but it is close to a constant-score/single-class collapse.

## Postprocess

The demo uses region-aware postprocess via:

`region_aware -> contour_region_points`

The exported annotations have non-empty segmentations, distances, scores, and 360x180 point coordinates. The postprocess code is functioning mechanically, but the raw model score distribution is too weak and too narrow.

## Energy Map Rendering

The right-side demo map is rendered only from the model prediction JSON:

- no `labels_dev` content is used for the right-side map
- no ground truth overlay is drawn
- each frame renders a 360x180 equirectangular acoustic energy map
- predicted class, score, peak azimuth/elevation, and energy are displayed
- frames with no events would show `No predicted event`

For this first full training checkpoint, the rendered map is visible but weak and repetitive. The video overlay explicitly marks:

`Model prediction is weak after first full training.`

## Known Pipeline Issues

1. Most `frames_dev` directories are absent. The formal model path does not require them, but the demo selection requirement does. `fold4_room23_mix001` was selected because it has frames_dev.

2. The visual embedding cache is active, but structured object/pose tokens are disabled in this config. This limits the visual pathway.

3. The available fixed-run predictions are valid but collapsed to a single class with near-constant scores. This is a training/loss/postprocess problem, not a JSON formatting problem.

4. A full formal eval summary for the fixed run was not present in the experiment directory at inspection time. The current demo is therefore a prediction-quality diagnostic, not a claim of final model quality.
