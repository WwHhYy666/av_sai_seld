# Cache And Dataloader Audit

Date: 2026-05-26, Asia/Shanghai.

## Summary

The project has the caches needed for final heatmap-embedding AV training. The
best formal route is the compact cached config
`configs/av_heatmap_cached_aug.yaml`, which avoids the structured-token
cross-attention bottleneck while still feeding visual evidence into the model
through a `[T,96]` heatmap embedding.

## Audio Cache

Root: `data/audio_cache`

Manifest: `data/audio_cache/manifest.json`

Status:

- Covers 156 effective AV sequences.
- Excludes the 12 known missing-video sequences from the formal AV set.
- Uses 10 FPS frame alignment.
- Stores features shaped `[T,64,22]`.
- Feature channels include 4 log-magnitude channels, IPD cosine/sine for six
  microphone pairs, and compact GCC-PHAT spatial summaries.
- Sample tensors are finite and stored as float16.
- Dataset uses `load_audio_cache_segment()` when `data.use_audio_cache=true`,
  falling back to on-the-fly extraction only if the cache file is missing.

Observed sample:

- `fold4_room23_mix001`: audio cache `[607,64,22]`, label max frame 606.
- `fold3_room9_mix008`: audio cache `[1297,64,22]`.

The one-frame differences seen between some audio and visual files are handled
by chunk padding and by label/audio duration based `max_label_frame`.

## Visual Caches

Full visual cache:

- Root: `data/visual_cache`
- Manifest: `data/visual_cache/manifest.json`
- Covers 156 effective AV sequences.
- Stores `heatmaps [T,24,9,36]`, `heatmap_embedding [T,96]`,
  `visual_tokens [T,26,12]`, masks, confidence, frame indices, and metadata.
- Sample tensors are finite.

Compact visual embedding cache:

- Root: `data/visual_cache_embedding`
- Manifest: `data/visual_cache_embedding/manifest.json`
- Cache type: `heatmap_embedding_only`
- Covers 156 effective AV sequences.
- Stores only `heatmap_embedding [T,96]` plus frame indices and metadata.
- Typical file sizes are around 0.1 MB to 0.46 MB, versus multi-MB full visual
  cache files.

External DINO/RTMPose heatmap source:

- Root:
  `/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache`
- Contains 156 `.npz` files under `video_dev`.
- Previous audit confirmed 10 FPS, 24 heatmap channels, bbox/keypoint arrays,
  and no missing valid AV cache files.

## Heatmap-Embedding Formal Config

`configs/av_heatmap_cached_aug.yaml` sets:

- `data.visual_cache_root: data/visual_cache_embedding`
- `data.require_video: true`
- `data.require_visual_cache: true`
- `visual.visual_mode: heatmap_embedding`
- `visual.use_heatmap_encoder: false`
- `visual.use_heatmap_embedding: true`
- `visual.use_structured_tokens: false`
- `visual.use_object_tokens: false`
- `visual.use_pose_tokens: false`

At dataset load time, embedding-only cache files are loaded as the current
temporal crop. The model receives a valid visual mask and the `[T,96]`
embedding, then projects it into the gated cross-attention fusion path.

## Structured-Token Bottleneck

`configs/av_structured_tokens_cached.yaml` remains useful as an ablation, but it
is not suitable as the default 30 epoch run because each sample can require:

- Loading a full `.pt` visual cache with heatmaps, embedding, structured tokens,
  token masks, and confidences.
- Encoding heatmaps with a CNN.
- Cross-attending audio tokens against visual tokens that include heatmap
  sequence tokens plus roughly `96 x 26` structured tokens per chunk.

The 4-step structured-token diagnostic showed the loss can move, but the
throughput is much worse than the compact embedding path.

## Dataloader Behavior

Formal config:

- Batch size: 2
- Train sequences: 78
- Test/validation sequences: 78
- Chunk frames: 96
- `num_workers: 2`
- `persistent_workers: true`
- `prefetch_factor: 2`
- Pin memory enabled automatically on CUDA.

Training logs now record:

- total audio/video/label sequence counts
- missing visual cache count
- excluded missing-video count and names
- effective train and val/test sequence counts
- visual sample shapes
- `data_time`
- `step_time`
- epoch time
- peak GPU memory

The 3 epoch heatmap-embedding diagnostic reported normal training step times
after warmup, usually around 0.13 to 0.22 seconds. Validation is slower because
it scans 78 validation records each epoch, but the observed full-dataset
diagnostic throughput is enough for a 30 epoch run on the RTX 3090.

## Current Recommendation

Use `configs/av_heatmap_cached_aug.yaml` for formal training. Keep
`av_structured_tokens_cached.yaml` as an ablation only. If additional throughput
work is needed later, the next best steps are direct embedding dropout/noise,
memory-mapped cache storage, and a validation mode that can trade off frequency
against full-split coverage.

