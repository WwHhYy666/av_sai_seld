# AV-SELD

Audio-Visual Semantic Acoustic Imaging SELD project for DCASE-style Task 3 pipelines.  
This repo contains training, inference, evaluation, data utilities, and experiment documentation.

## 1. Repository Layout

```text
av_seld/
├── av_seld/            # Python package: train/infer/evaluate and modules
├── configs/            # YAML configs for train/debug/infer variants
├── docs/               # Analysis and experiment reports
├── data/               # Local data helpers only (large data/caches ignored by git)
├── experiments/        # Training outputs (ignored by git)
├── outputs/            # Inference/evaluation outputs (ignored by git)
└── requirements_extra.txt
```

## 2. Environment

Use your own Python/conda environment (3.10+ recommended).  
Install required runtime dependencies first (PyTorch, torchaudio, OpenCV, scipy, Pillow, PyYAML, soundfile), then optional extras:

```bash
pip install -r requirements_extra.txt
```

## 3. Data Configuration

All paths are configured in YAML files under `configs/` (for example `configs/av_conformer.yaml`).

Before training/inference, update config paths to your local dataset locations:
1. audio root
2. video root
3. label root
4. extracted frame root
5. optional visual-cache root

The repository does **not** track raw datasets, feature caches, checkpoints, or generated predictions.

## 4. Quick Start

Inspect dataset:

```bash
python -m av_seld.scripts.inspect_dataset \
  --config configs/av_conformer.yaml \
  --max_sequences 5
```

Extract 10 FPS frames:

```bash
python -m av_seld.scripts.extract_frames_10fps \
  --config configs/av_conformer.yaml
```

Build audio cache (optional but recommended for full runs):

```bash
python -m av_seld.scripts.build_audio_cache \
  --config configs/av_conformer.yaml
```

Train:

```bash
python -m av_seld.train --config configs/av_conformer_aug.yaml
```

Infer:

```bash
python -m av_seld.infer \
  --config configs/av_conformer.yaml \
  --checkpoint experiments/<run>/best_loss.ckpt \
  --split test \
  --output_dir outputs/<run>/pred_json
```

Validate + evaluate:

```bash
python -m av_seld.evaluation.validate_json --pred_dir outputs/<run>/pred_json
python -m av_seld.evaluate \
  --config configs/av_conformer.yaml \
  --pred_dir outputs/<run>/pred_json \
  --split test
```

## 5. Git Tracking Policy

Tracked:
1. source code (`av_seld/`)
2. configs (`configs/`)
3. docs (`docs/`)
4. minimal metadata in `data/` (for example exclusion lists)

Ignored:
1. large datasets and caches in `data/`
2. training outputs in `experiments/`
3. inference outputs in `outputs/`
4. local logs, checkpoints, and Python cache files

See `.gitignore` for details.
