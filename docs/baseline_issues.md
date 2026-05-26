# Baseline Notes

The local official baseline clone is at:

`/home/wanghuayang/code/DCASE2026_Task3_SAISELD_baseline-main`

Reusable ideas:

- 10 FPS extraction with `fps=10,scale=360:180` and `-start_number 0`.
- DCASE JSON structure with one top-level `annotations` key.
- Segmentation point triplets `[x, y, intensity]` on the 360x180 canvas.
- Rendered spherical Gaussian energy-map evaluation with sigma around 6 degrees.
- Careful warning that missing frame 0 causes alignment errors.

Not reused as the main model:

- UpLAM acoustic back-projection backbone.
- 12-channel RGB+UpLAM Mask R-CNN architecture.
- Mask R-CNN heads and torchvision detection training loop.

Local path constants inside the baseline point to old `/data3` or `/gpfs` scratch locations and are not valid for this server without edits. This project keeps all paths in YAML config instead.
