# DINO + RTMPose Heatmap Cache Audit

Cache root: `/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/features/dino_pose_heatmap_cache`

## Directory And File Types

Total files: 156
- `.npz`: 156

## Coverage

Cache sequence files: 156
Valid AV dev sequences expected: 156
Missing valid AV cache files: 0
Excluded missing-video sequences present in cache: 0
Extra cache keys not matched to valid labels: 0

Missing valid AV cache examples: none

Excluded present: none

## Format

Observed FPS value: `10.0`
Contains bbox arrays: `True`
Contains keypoint coordinate arrays: `True`
Contains confidence arrays: `True`
Contains raw DINO embedding: `False`
Contains raw RTMPose person token: `False`

The cache contains low-resolution heatmaps plus raw detection boxes/keypoints/confidences. It does not expose raw DINO embeddings or RTMPose person-token embeddings in the inspected `.npz` files.

## Channel Semantics

- `channel_names`: female, male, cell_phone, sink, guitar, door, female_pose_face, female_pose_left_hand, female_pose_right_hand, female_pose_left_elbow, female_pose_right_elbow, female_pose_left_knee, female_pose_right_knee, female_pose_left_foot, female_pose_right_foot, male_pose_face, male_pose_left_hand, male_pose_right_hand, male_pose_left_elbow, male_pose_right_elbow, male_pose_left_knee, male_pose_right_knee, male_pose_left_foot, male_pose_right_foot
- `occupancy_channel_names`: female, male, cell_phone, sink, guitar, door
- `pose_channel_names`: female_pose_face, female_pose_left_hand, female_pose_right_hand, female_pose_left_elbow, female_pose_right_elbow, female_pose_left_knee, female_pose_right_knee, female_pose_left_foot, female_pose_right_foot, male_pose_face, male_pose_left_hand, male_pose_right_hand, male_pose_left_elbow, male_pose_right_elbow, male_pose_left_knee, male_pose_right_knee, male_pose_left_foot, male_pose_right_foot
- `pose_group_names`: face, left_hand, right_hand, left_elbow, right_elbow, left_knee, right_knee, left_foot, right_foot
- `raw_label_names`: female, male, cell phone, sink, guitar, door
- `keypoint_names`: nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle

## Frame Alignment Samples

- `dev-test-sony/fold4_room23_mix001`: cache_frames=608, extracted_frames=608, starts_0000=True
- `dev-test-sony/fold4_room23_mix002`: cache_frames=448, extracted_frames=0, starts_0000=False

## Sample Tensor Keys

### `fold4_room23_mix001.npz`
- `heatmaps`: shape=[608, 24, 9, 36], dtype=float16
- `fps`: shape=[], dtype=float32, value=10.0
- `channel_names`: shape=[24], dtype=<U23
- `heatmap_shape`: shape=[3], dtype=int32
- `coordinate_transform`: shape=[], dtype=<U18, value=azimuth_flipped_v2
- `occupancy_channel_names`: shape=[6], dtype=<U10
- `pose_channel_names`: shape=[18], dtype=<U23
- `pose_group_names`: shape=[9], dtype=<U11
- `temporal_smoothing`: shape=[5], dtype=float32
- `det_thr`: shape=[], dtype=float32, value=0.25
- `person_det_thr`: shape=[], dtype=float32, value=0.20000000298023224
- `gender_track_iou`: shape=[], dtype=float32, value=0.20000000298023224
- `raw_num_detections`: shape=[608], dtype=int16
- `raw_label_ids`: shape=[608, 64], dtype=int16
- `raw_scores`: shape=[608, 64], dtype=float32
- `raw_bboxes_xyxy_norm`: shape=[608, 64, 4], dtype=float32
- `raw_keypoints_xy_norm`: shape=[608, 64, 17, 2], dtype=float32
- `raw_keypoint_scores`: shape=[608, 64, 17], dtype=float32
- `raw_truncated`: shape=[608], dtype=bool
- `raw_label_names`: shape=[6], dtype=<U10
- `raw_max_detections`: shape=[], dtype=int32, value=64
- `keypoint_names`: shape=[17], dtype=<U14
- `video`: shape=[], dtype=<U99, value=/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/video_dev/dev-test-sony/fold4_room23_mix001.mp4

### `fold4_room23_mix002.npz`
- `heatmaps`: shape=[448, 24, 9, 36], dtype=float16
- `fps`: shape=[], dtype=float32, value=10.0
- `channel_names`: shape=[24], dtype=<U23
- `heatmap_shape`: shape=[3], dtype=int32
- `coordinate_transform`: shape=[], dtype=<U18, value=azimuth_flipped_v2
- `occupancy_channel_names`: shape=[6], dtype=<U10
- `pose_channel_names`: shape=[18], dtype=<U23
- `pose_group_names`: shape=[9], dtype=<U11
- `temporal_smoothing`: shape=[5], dtype=float32
- `det_thr`: shape=[], dtype=float32, value=0.25
- `person_det_thr`: shape=[], dtype=float32, value=0.20000000298023224
- `gender_track_iou`: shape=[], dtype=float32, value=0.20000000298023224
- `raw_num_detections`: shape=[448], dtype=int16
- `raw_label_ids`: shape=[448, 64], dtype=int16
- `raw_scores`: shape=[448, 64], dtype=float32
- `raw_bboxes_xyxy_norm`: shape=[448, 64, 4], dtype=float32
- `raw_keypoints_xy_norm`: shape=[448, 64, 17, 2], dtype=float32
- `raw_keypoint_scores`: shape=[448, 64, 17], dtype=float32
- `raw_truncated`: shape=[448], dtype=bool
- `raw_label_names`: shape=[6], dtype=<U10
- `raw_max_detections`: shape=[], dtype=int32, value=64
- `keypoint_names`: shape=[17], dtype=<U14
- `video`: shape=[], dtype=<U99, value=/home/wanghuayang/code/AV-SELD/data_dcase2023_task3/video_dev/dev-test-sony/fold4_room23_mix002.mp4

