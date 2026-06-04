# Static Boundary Blob Failure Diagnosis

Run: `experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`

Demo sequence: `dev-test-sony/fold4_room23_mix001`

Debug root: `outputs/demo_static_blob_debug/fold4_room23_mix001`

## 1. Symptom

The prediction-only demo shows a nearly fixed acoustic semantic energy map. The visible right-side map has two orange blobs near the left and right horizontal boundaries, with label `5: domestic sounds` and score near `0.41`.

The two visible blobs are the visual appearance of one prediction near the equirectangular x-boundary. Points near `x=359` are wrapped by the renderer, so part of the same region appears near the left edge.

## 2. Training And Existing Report Evidence

From `train.log`, `metrics.csv`, `training_issue_diagnosis.md`, `docs/final_training_report.md`, and `docs/first_full_training_diagnosis.md`:

- Training loss decreased from `10.0014` at the first step to `4.7745` at the final logged train step.
- Validation loss improved until epoch 8, then worsened: best `val_loss=5.014610` at epoch 8, final `val_loss=5.203791`.
- Validation energy loss improved from `0.5258` at epoch 0 to best `0.272223` at epoch 8, then worsened to `0.296301`.
- Peak loss collapsed almost monotonically: validation peak went from `0.0790` to `0.001458` at epoch 8 and `0.000187` at epoch 29.
- Pearson is logged as Pearson loss, not raw correlation. It stayed around `0.805-0.870`, meaning weak positive correlation (`1 - loss` around `0.13-0.19`), not a strongly useful map alignment.
- The formal summary reports localization error `104.485370 deg`, close to unusable localization.
- Existing demo report already showed a severe export collapse: 607 annotations, all `category_id=5`, score std `0.000855`.
- Resolved postprocess export mode was `contour_region_points`, with `activity_threshold=0.3`, `energy_threshold=0.28`, `peak_threshold=0.3`, `relative_threshold=0.45`, `min_instance_score=0.4`.
- No evidence of a fixed default fallback blob in config. The postprocess code has an argmax fallback only when no peak survives, but it uses the current frame score map rather than a hard-coded coordinate.

## 3. Prediction JSON Dynamics

Report: `outputs/demo_static_blob_debug/fold4_room23_mix001/prediction_dynamics_report.md`

For all 607 predicted frames:

- Annotation count: `607`
- Category distribution: `{5: 607}`
- `metadata_frame_index`: contiguous from `0` to `606`
- Score mean/std/min/max: `0.409033 / 0.000855 / 0.407297 / 0.413186`
- Centroid x mean/std/range: `351.232 / 0.233 / 349.936-351.508`
- Centroid y mean/std/range: `120.998 / 0.116 / 120.603-121.325`
- Unique sparse energy argmax positions: `3`
- Boundary frames by centroid/argmax: `607/607`
- Nonzero sparse area: always `72` points

Conclusion: the prediction JSON itself is spatially static and boundary-locked. This rules out a pure demo rendering bug as the main cause.

## 4. Raw Model Output Vs Postprocess

Report: `outputs/demo_static_blob_debug/fold4_room23_mix001/raw_vs_postprocess/raw_vs_postprocess_report.md`

For frames 0-99 from `best_composite.ckpt`:

- Raw top-class distribution: `{5: 100}`
- Postprocess category distribution: `{5: 100}`
- Raw argmax unique positions: `1`
- Raw argmax x/y std: `0.000 / 0.000`
- Raw boundary argmax frames: `100/100`
- Postprocess argmax unique positions: `3`
- Postprocess boundary argmax frames: `100/100`
- Raw selected-energy frame-to-frame L1 mean/max: `0.00036792 / 0.00255864`
- Raw peak frame-to-frame L1 mean/max: `0.00042774 / 0.00288872`
- Activity frame-to-frame L1 mean/max: `0.00050568 / 0.00414394`

Interpretation:

- The raw tensors have tiny numeric frame-to-frame changes.
- The raw spatial maximum does not move at all.
- Postprocess does not turn a spatially dynamic raw map into a static map.
- Postprocess reflects the fixed raw peak at the boundary.

Conclusion: the primary root cause is raw model spatial collapse, not postprocess.

## 5. Demo Rendering Check

The demo script now writes `frame_prediction_debug.csv`.

Fixed-demo report: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo/demo_generation_report.md`

Frame mapping evidence:

- `demo_frame_idx=0` uses `pred_frame_idx=0`, `video_frame_idx=0`
- `demo_frame_idx=1` uses `pred_frame_idx=1`, `video_frame_idx=3`
- `demo_frame_idx=2` uses `pred_frame_idx=2`, `video_frame_idx=6`

The video is about `29.97 FPS`, while prediction is rendered at `10 FPS`, so the `0,3,6,...` video-frame mapping is expected. The right-side map is regenerated for every demo frame from `by_frame[pred_frame_idx]`.

Conclusion: no evidence that demo rendering reuses frame 0, the last frame, or a cached rendered map. The rendered map is static because the prediction data is static.

## 6. Coordinate And Wrap Tests

Report: `outputs/coordinate_render_tests/coordinate_rendering_test_report.md`

All deterministic coordinate tests passed:

- center `x=180,y=90` renders at the center
- `x=0,y=90` renders at the left boundary and wraps to the right
- `x=359,y=90` renders at the right boundary and wraps to the left
- `x=90,y=90` renders at quarter width
- `x=270,y=90` renders at three-quarter width
- azimuth/elevation round trip tests passed

Conclusion: the left/right double blob is expected wrap behavior for a source near `x=359`; the coordinate renderer is not the reason the model chooses the boundary every frame.

## 7. Audio / Visual Feature Dynamics

Report: `outputs/demo_static_blob_debug/fold4_room23_mix001/feature_dynamics/feature_dynamics_report.md`

Frames 0-199:

- Audio shape: `(200, 64, 22)`
- Audio L1 frame-to-frame diff mean/std: `0.12093629 / 0.00594698`
- Visual heatmap tensor diff is zero because this run uses `heatmap_embedding_only`; the heatmap tensor loaded into the model is intentionally empty.
- Heatmap embedding shape: `(200, 96)`
- Heatmap embedding L1 frame-to-frame diff mean/std: `0.00342069 / 0.00248001`
- Visual valid frames: `200/200`
- Dataset test `__getitem__` returns frame indices `0-95`
- Dataset train random crop sampled starts `[485, 188, 465, 289, 143]`

Conclusion: audio features vary, heatmap embeddings vary, sequence frame counts align, and dataset temporal indexing is not frozen. The empty visual heatmap tensor is expected for the configured embedding-only cache path.

## 8. GT Vs Prediction

Report: `outputs/demo_static_blob_debug/fold4_room23_mix001/gt_vs_pred/gt_vs_pred_report.md`

Frames 0-199:

- GT event count mean/std: `2.305 / 0.801`
- Pred event count mean/std: `1.000 / 0.000`
- GT centroid x mean/std/range: `207.984 / 14.444 / 171.047-247.188`
- Pred centroid x mean/std/range: `351.249 / 0.204 / 350.309-351.508`
- GT boundary centroid frames: `0/200`
- Pred boundary centroid frames: `200/200`

Conclusion: GT labels for this sequence are dynamic and not boundary-locked. The model prediction is not simply displaying a boundary-locked GT or label-rendering artifact.

## 9. Root Cause Classification

Primary root cause: **model raw output spatial collapse**.

Evidence:

- Raw top class is always category 5.
- Raw spatial argmax is exactly fixed for 100/100 inspected frames.
- Raw boundary argmax occurs for 100/100 inspected frames.
- Prediction JSON repeats the same class, score range, centroid, and area for all 607 frames.
- GT and input features are dynamic, so the collapse is not explained by static input or static labels.

Secondary visual factor: **equirectangular wrap makes the single boundary blob appear as two edge blobs**.

Rejected as primary causes:

- Postprocess: rejected. It reflects the fixed raw peak and does not create a hard-coded blob.
- Demo rendering: rejected. Frame mapping is correct and rendered maps are regenerated per frame.
- Coordinate transform: rejected by deterministic tests and GT comparison.
- Cache/dataloader: rejected for audio and heatmap embedding dynamics; no frozen sequence indexing found.
- GT label rendering: rejected for this demo sequence; GT is dynamic and not boundary-locked.

## 10. Code Changes

Added diagnostic scripts:

- `av_seld/scripts/analyze_prediction_dynamics.py`
- `av_seld/scripts/debug_raw_vs_postprocess.py`
- `av_seld/scripts/test_coordinate_rendering.py`
- `av_seld/scripts/inspect_feature_dynamics.py`
- `av_seld/scripts/compare_gt_vs_pred.py`

Updated demo script:

- `av_seld/scripts/make_av_seld_demo.py`
  - writes `frame_prediction_debug.csv`
  - records `video_frame_idx`, `pred_frame_idx`, event count, top category, score, centroid, peak, and nonzero area
  - adds the weak-prediction note: `Weak prediction after first training; visualization shows model output only.`

Generated fixed diagnostic demo:

- `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo/demo_av_seld_fixed.mp4`
- `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo/mp4_validation_report.txt`
- `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo/debug_frames/`
- `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo/frame_prediction_debug.csv`

The fixed demo still shows the model's weak/static prediction because the model output itself is static. It does not use GT and does not fabricate motion.

## 11. Retraining Is Required

This failure cannot be fully fixed by changing demo rendering or postprocess thresholds. A new training run is required because the raw model map has already collapsed spatially before postprocess.

Recommended next training changes:

- Add per-epoch raw-output diagnostics: top class distribution, activity score histogram, raw energy argmax trajectory, raw peak argmax trajectory, and exported category histogram.
- Increase class/activity supervision pressure. The current `activity` loss weight is `0.05`, while exported predictions are single-class.
- Add stronger false-positive and class-prior penalties so category 5 cannot dominate every active frame.
- Rebalance energy/peak losses. Peak loss collapsed to near zero without useful localization, so peak alone is not a sufficient localization objective.
- Add explicit centroid/DOA loss on active instances, using circular azimuth distance, so the model is penalized for fixed boundary peaks.
- Calibrate postprocess after raw maps become spatially dynamic; threshold changes alone should not be used to hide raw collapse.
- Use early stopping around the epoch-8 validation optimum instead of the later over-smoothed checkpoints.
- Consider enabling richer visual supervision or structured visual tokens in a short ablation, because this run only used compact heatmap embeddings.

Minimum validation before another full run:

- Overfit one short sequence and verify raw argmax follows GT over time.
- Run inference on one validation sequence after each epoch and save raw-vs-postprocess reports.
- Verify prediction JSON has multiple categories when GT has multiple active categories.
- Verify centroid std and raw argmax unique positions are not near zero.
- Keep the coordinate and feature-dynamics tests as preflight checks.

## 12. Comprehensive Fix And Formal Retraining

New formal run:

- `experiments/20260528_163655_full_heatmap_cached_fix2_coord_prior_static_blob_repair`
- Config: `configs/av_heatmap_cached_aug_fix2.yaml`
- Checkpoint used for demo: `best_loss.ckpt`
- Best validation loss: epoch 28, `val_loss=34.101734`
- Best epoch-28 validation metrics: `val_energy=0.755503`, `val_peak=3.483668`, `val_pearson=0.769091`, `val_centroid=0.237303`, `val_coord_dynamics=0.013965`

The fix changed the training path, not just visualization:

- `av_seld/models/decoder.py`
  - Added a `CoordinateGaussianMapHead`.
  - Each frame/class predicts a normalized coordinate, then renders a differentiable circular-x Gaussian map.
  - Initialized energy/peak amplitudes with negative logit bias to avoid the old all-0.5 dense-map start.
  - Disabled the low-rank residual path for fix2 with `coord_residual_scale: 0.0`.
  - Added `coord_prior_blend` so visual heatmap coordinate statistics can provide a small dynamic spatial anchor.
- `av_seld/models/av_sai_transformer.py`
  - Added aligned visual-prior features from the 192-D heatmap embedding.
  - Injects per-frame visual coordinate/confidence/area features into the audio-visual token stream.
  - Passes a per-frame visual coordinate prior into the coordinate Gaussian decoder.
- `av_seld/models/losses.py`
  - Added spatial distribution CE for dense maps.
  - Added direct circular coordinate loss on `coord_xy`.
  - Added coordinate dynamics loss so moving GT cannot be matched by a completely fixed per-class average point.
  - Reduced the incentive to win by smooth/static maps; fix2 sets `smoothness: 0.0`.
- `av_seld/train.py`
  - Added automatic activity `pos_weight`.
  - Added per-epoch raw-output diagnostics in `diagnostics.csv`.
  - Logs raw top-class distribution, raw argmax unique count, x/y std, boundary fraction, score statistics, and activity statistics.
- `configs/av_heatmap_cached_aug_fix2.yaml` and `configs/loss_profiles.yaml`
  - Enabled `map_head: coord_gaussian`.
  - Enabled `use_aligned_visual_prior: true`.
  - Set `coord_prior_blend: 0.25`.
  - Increased centroid and coordinate dynamics supervision.

Formal training diagnostics:

- Epoch 0: raw top class `{0: 288}`, `raw_argmax_unique=6`, `x_std=1.452`, `y_std=0.000`, `boundary=0.000`.
- Epoch 10: raw top classes `{0: 254, 1: 33, 5: 1}`, `raw_argmax_unique=16`, `x_std=5.247`, `y_std=0.658`, `boundary=0.000`.
- Epoch 11: raw top classes `{0: 261, 5: 27}`, `raw_argmax_unique=22`, `x_std=4.010`, `y_std=2.180`, `boundary=0.000`.
- Epoch 28 best-loss checkpoint: raw top class `{5: 288}`, `raw_argmax_unique=11`, `x_std=1.040`, `y_std=0.375`, `boundary=0.000`.
- Final epoch 29: raw top class `{5: 288}`, `raw_argmax_unique=7`, `x_std=0.986`, `y_std=0.291`, `boundary=0.000`.

Interpretation:

- The original boundary-locked raw collapse is fixed: raw boundary fraction stayed `0.000` during the new formal run.
- The model no longer produces a single invariant boundary peak; best-loss diagnostics show multiple raw argmax positions.
- The remaining weakness is semantic/class bias, especially toward category 5 in later epochs. This is weaker than the original failure but still needs another training iteration for good SELD quality.

## 13. New Demo And Post-Training Diagnostics

New demo directory:

- `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/`

Main outputs:

- MP4: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/demo_av_seld_fixed.mp4`
- Prediction JSON: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/pred_json/fold4_room23_mix001.json`
- Demo report: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/demo_generation_report.md`
- MP4 validation: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/mp4_validation_report.txt`
- Debug frames: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/debug_frames/`
- Raw-vs-postprocess: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/raw_vs_postprocess/raw_vs_postprocess_report.md`
- Feature dynamics: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/feature_dynamics/feature_dynamics_report.md`
- GT-vs-pred: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/gt_vs_pred/gt_vs_pred_report.md`
- Coordinate tests: `outputs/demo_static_blob_debug/fold4_room23_mix001/fixed_demo_coord_prior_20260528/coordinate_render_tests/coordinate_rendering_test_report.md`

MP4 validation:

- Video codec: `h264`
- Pixel format: `yuv420p`
- Frame rate: `10/1`
- Duration: `20.000000`
- Audio codec: `aac`
- Audio sample rate: `24000`
- Audio channels: `2`
- OpenCV first frame readable: `True`

Prediction JSON dynamics after the fix:

- Frames with predictions: `607`
- Annotation count: `2308`
- Metadata frame index contiguous: `True`
- Category distribution: `{0: 607, 1: 607, 5: 607, 6: 428, 8: 52, 9: 7}`
- Score mean/std/min/max: `0.410856 / 0.056484 / 0.300438 / 0.531713`
- Centroid x mean/std/range: `245.791 / 10.011 / 207.036-269.216`
- Centroid y mean/std/range: `110.301 / 1.683 / 103.805-113.030`
- Unique sparse energy argmax positions: `36`
- Boundary frames by centroid/argmax: `0/607`
- Frame-to-frame map L1 mean/max: `0.00130068 / 0.00416115`

New diagnosis flags:

- `single_category: False`
- `constant_scores_std_lt_0.002: False`
- `spatially_static_centroid_and_argmax: False`
- `boundary_locked: False`

Raw-vs-postprocess after the fix, frames 0-99:

- Raw top-class distribution: `{5: 100}`
- Postprocess category distribution: `{0: 100}`
- Raw argmax unique positions: `29`
- Postprocess argmax unique positions: `14`
- Raw argmax x/y std: `2.880 / 1.417`
- Postprocess argmax x/y std: `2.841 / 1.375`
- Raw boundary argmax frames: `0/100`
- Postprocess boundary argmax frames: `0/100`
- Raw selected-energy frame-to-frame L1 mean/max: `0.00164424 / 0.00704720`
- Raw peak frame-to-frame L1 mean/max: `0.00724503 / 0.02908678`
- Activity frame-to-frame L1 mean/max: `0.00403707 / 0.01481981`

Raw-vs-postprocess conclusion:

- Raw energy, raw peak, and activity are numerically dynamic.
- Raw spatial argmax is not static and not boundary-locked.
- Postprocess does not create a fixed blob and does not convert dynamic raw maps into static maps.
- No fixed fallback blob was invoked.

Feature dynamics after the fix:

- Audio L1 frame-to-frame diff mean/std: `0.12093629 / 0.00594698`
- Visual heatmap embedding L1 diff mean/std: `0.00629988 / 0.00560120`
- Visual valid frames: `200/200`
- Dataset test frame indices: `0-95`
- Train random crop starts over five reads: `[476, 257, 7, 34, 491]`

Coordinate and GT checks after the fix:

- Coordinate rendering tests: overall pass `True`.
- GT is dynamic and not boundary locked.
- Prediction is also not boundary locked and no longer static by centroid std.
- GT centroid x/y std over frames 0-199: `14.444 / 5.752`.
- Prediction centroid x/y std over frames 0-199: `6.925 / 1.285`.
- Prediction remains less dynamic than GT and is spatially biased to the right: GT x mean `207.984`, prediction x mean `250.003`.

## 14. Remaining Work

This round fixes the static boundary double-blob failure, but the model is still not a high-quality SELD model:

- Later epochs still show semantic bias toward category 5 in raw top-class diagnostics.
- Prediction centroid dynamics are weaker than GT, especially in y.
- Predicted x is systematically right-shifted relative to GT on `fold4_room23_mix001`.

Recommended next training iteration:

- Add stronger multi-label semantic calibration: per-class focal/asymmetric BCE or class-balanced sampling, with explicit false-positive control on always-on classes.
- Add a validation selector that penalizes raw top-class collapse, not only dense-map loss.
- Train/evaluate with a checkpoint chosen by combined centroid + category diversity metrics, not by validation loss alone.
- Consider structured visual tokens again after the coordinate head is stable; the current formal fix uses compact heatmap embeddings only.
