# Visual Cache Build Report

Source: `/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache`
Output root: `/home/wanghuayang/code/av_seld/data/visual_cache_embedding_fix2`

Sequences considered: 156
Built: 156
Skipped existing: 0
Missing source: 0
Failed: 0

The builder keeps the original 24-channel heatmap and derives compact structured tokens from real cache contents. It does not fabricate raw DINO embeddings when they are absent.

Generated tensors per sequence:

- `heatmaps`: `[T, 24, 9, 36]`
- `heatmap_embedding`: `[T, 96]` from per-channel max/mean/sum/area.
- `visual_tokens`: `[T, max_object_tokens + max_pose_tokens, 12]`.
- `visual_token_mask` and `visual_token_confidence`: same token timeline.
- `frame_indices`: `[T]`, 0-based, 10 FPS.

## Sample

`/home/wanghuayang/code/av_seld/data/visual_cache_embedding_fix2/dev-train-sony/fold3_room21_mix013.pt`

- `heatmap_shape`: `[651, 24, 9, 36]`
- `heatmap_embedding_shape`: `[651, 192]`
- `visual_tokens_shape`: `[651, 26, 12]`
- `raw_available`: `{'dino': False, 'rtmpose': True, 'bbox': True, 'keypoint': True}`
