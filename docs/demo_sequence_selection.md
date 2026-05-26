# Demo Sequence Selection

Date: 2026-05-26

## Selection Criteria

The final demo sequence had to provide:

- mic audio
- original video
- frames_dev frames
- audio cache
- visual heatmap embedding cache
- successful inference with the current `best_composite.ckpt`
- non-empty prediction JSON
- renderable 360x180 acoustic semantic energy maps

Ground truth labels were not used to generate the demo map.

## Candidate Scan

The current fixed-run prediction directory was inspected while a separate full-split inference output was being populated. Available prediction files validated successfully, but all inspected predictions showed the same collapse pattern: only category `5`, nearly one annotation per predicted frame, and score std around `8e-4`.

Representative candidates:

| sequence | split | mic | video | frames_dev | audio cache | visual cache | prediction summary | decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fold4_room23_mix001` | `dev-test-sony` | yes | yes | yes, 608 frames | `(607,64,22)` | `(608,96)` | 607 anns, category 5 only, score std 0.000855 | selected |
| `fold4_room23_mix007` | `dev-test-sony` | yes | yes | no | `(1260,64,22)` | `(1261,96)` | 1260 anns, category 5 only, score std 0.000836 | rejected: no frames_dev |
| `fold4_room24_mix001` | `dev-test-sony` | yes | yes | no | exists | exists | 1788 anns, category 5 only, score std 0.000892 | rejected: no frames_dev |
| `fold4_room15_mix003` | `dev-test-tau` | yes | yes | no | exists | exists | 2710 anns, category 5 only, score std 0.000819 | rejected: no frames_dev |
| `fold3_room22_mix003` | `dev-train-sony` | yes | yes | yes | exists | exists | train/debug candidate, not preferred over test candidate | not selected |

Because the model predictions are collapsed, event richness was not a meaningful discriminator: longer files simply have more one-per-frame category-5 annotations. Asset completeness and using a test split sequence were stronger criteria.

## Final Choice

Selected sequence:

`dev-test-sony/fold4_room23_mix001`

Demo clip:

- start: 0.0 s
- duration: 20.0 s
- fps: 10
- frames: 200

Why this sequence:

1. It is the test-split candidate that satisfies all required assets, including frames_dev.
2. Model inference succeeds with the first full training checkpoint.
3. The prediction JSON is valid and non-empty.
4. The video has visible people/source activity in the first 20 seconds.
5. The generated MP4 is standards-compliant and playable.

Important caveat:

The selected demo is honest but weak. It shows the model's current first-training prediction behavior, including the single-class, near-constant-score failure mode. The video overlay therefore states: `Model prediction is weak after first full training.`
