# First Full Training Diagnosis

Date: 2026-05-26

Experiment:

`experiments/20260526_125811_full_heatmap_cached_energy_focus_fix1_labelspan`

## Training Result Summary

The first corrected formal run completed normally:

- completed epochs: 30 / 30
- final epoch / step: 29 / 1170
- training time: 2075.7 seconds
- reported peak GPU memory: 1747.9 MB
- effective train sequences: 78
- effective validation/test sequences: 78
- checkpoint to use for inference: `best_composite.ckpt`

No `NaN`, `Inf`, `Traceback`, `ERROR`, or warning lines were found in `train.log` or `metrics.csv`.

The best validation point is early, not at the final epoch:

| point | epoch | val loss | val energy | val peak | val Pearson loss | val distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first validation | 0 | 7.453372 | 0.525805 | 0.078980 | 0.869653 | 0.084789 |
| best loss/energy/Pearson | 8 | 5.014610 | 0.272223 | 0.001458 | 0.805496 | 0.037410 |
| final | 29 | 5.203791 | 0.296301 | 0.000187 | 0.813640 | 0.028879 |

Train loss continued downward from 10.0014 at the first step to 4.7745 at the final step. Validation loss improved rapidly through epoch 8, then drifted upward for the rest of training. This is an overfitting and over-smoothing pattern, not a crash.

## Key Abnormal Findings

1. Validation loss, validation energy loss, and validation Pearson loss all worsened after the epoch 8 optimum while training loss kept improving.

2. Peak loss collapsed almost monotonically to near zero. This did not translate into better semantic map overlap or useful varied predictions, so it is likely optimizing an easy/degenerate target rather than robust localization.

3. Distance loss continued improving through the final epoch, but this is not enough to rescue the acoustic map quality. The model can reduce distance regression loss while still exporting weak or mislocalized events.

4. Current prediction JSONs generated from `best_composite.ckpt` are valid, but they show a severe collapse: every inspected prediction file exports only category `5`, usually one annotation per predicted frame, with score standard deviation around `8e-4`. For example, the selected demo sequence has 607 annotations, all category 5, score std `0.000855`.

5. There is no completed full formal evaluation summary for this fixed run in the experiment directory. The available prediction evidence indicates that IoU/AP50 are unlikely to be meaningfully improved yet, because the predictions are nearly constant and single-class.

6. The training log does not show a dataloader bottleneck. After startup, `data_time` is usually near zero and step time stays around 0.08-0.23 seconds.

7. Visual cache was loaded, but this run used heatmap embeddings only: `tokens=(96, 0, 12)`, `avg_token_confidence=0.0000`, and structured visual tokens were disabled. Visual information enters the model, but only through the compact heatmap embedding path.

## Likely Causes, Ranked

1. Loss and postprocess calibration are currently the most likely root cause. Activity loss is heavily downweighted (`0.05`), while energy/peak losses dominate. The postprocess minimum score is `0.4`, and the model exports scores around `0.408`, producing a near-threshold, near-constant single-class prediction pattern.

2. The training protocol overran the useful validation optimum. Epoch 8 was the best point for loss/energy/Pearson, while later epochs mainly improved distance/peak terms and worsened the acoustic energy map objective.

3. The model has not learned reliable semantic class separation. The category-5-only outputs point to a classification/activity failure more than a pure localization failure.

4. Visual features are probably underused. Heatmap embedding fusion is active, but structured object/pose tokens are disabled, and the inspected embedding cache contains no raw heatmaps in the file used by inference. This is consistent with the configured `heatmap_embedding` mode, but it limits visual grounding.

5. Label rendering and frame alignment are still risk areas. The label-span fix removed one known issue, and the selected demo sequence aligns well, but earlier cache inspection found many label/visual spans longer than mic-derived audio spans. This should be audited with rendered GT/pred overlays before another long run.

Model capacity is not the first suspect. The current behavior looks more like objective/postprocess/classification collapse than a hard architecture ceiling.

## Most Important Fixes

1. Rebalance the objective before another full run. Increase activity/classification pressure, add explicit false-positive penalties, and prevent peak loss from collapsing without map overlap improvement.

2. Calibrate postprocess thresholds on validation predictions. In particular, inspect `activity_threshold`, `energy_threshold`, `min_instance_score`, `relative_threshold`, and `max_classes_per_frame` against raw score distributions.

3. Add a small validation diagnostic that saves raw activity logits, energy map maxima, peak maxima, exported categories, and score histograms per epoch. This would have exposed the category-5 collapse early.

4. Verify label rendering and 360x180 orientation with a few GT/pred overlays. Check left-right wrap, vertical orientation, and frame index alignment before retraining.

5. Test whether visual features actually help: compare audio-only, heatmap embedding, and structured-token visual modes on a short controlled run.

## Recommendation

Do not continue training from `last.ckpt`, and do not blindly resume this run. Use `best_composite.ckpt` only for diagnosis and demo generation.

The next serious step should be pipeline/loss/postprocess fixes plus short ablations, followed by a fresh training run with early stopping around the best validation epoch. A full retrain before fixing the collapse would likely reproduce the same weak predictions.
