from __future__ import annotations

import argparse
from pathlib import Path

import torch

from av_seld.data.audio_features import extract_features_for_segment, load_audio_cache_segment
from av_seld.data.dataset import discover_sequences, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.data.video_features import load_visual_cache_segment
from av_seld.evaluation.validate_json import validate_dir
from av_seld.models import build_model
from av_seld.models.postprocess import outputs_to_annotations, write_json
from av_seld.utils.checkpoint import load_checkpoint
from av_seld.utils.config import apply_loss_profile, apply_overrides, load_config
from av_seld.utils.logging import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_sequences", type=int, default=None)
    parser.add_argument("--loss_profile", default=None)
    parser.add_argument("--postprocess.export_mode", dest="postprocess_export_mode", default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.loss_profile:
        cfg = apply_loss_profile(cfg, args.loss_profile)
    cfg = apply_overrides(cfg, args.set)
    if args.postprocess_export_mode:
        cfg.setdefault("postprocess", {})["export_mode"] = args.postprocess_export_mode
    logger = setup_logging()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device).eval()
    load_checkpoint(args.checkpoint, model, map_location=device)
    write_missing_video_exclusion_files(cfg, scan_sequence_inventory(cfg))
    records = discover_sequences(cfg, args.split, max_sequences=args.num_sequences)
    excluded = load_exclusion_list(cfg)
    leak = sorted(excluded & {sequence_key(r.split_dir, r.sequence) for r in records})
    if bool(cfg.get("data", {}).get("require_video", False)) and leak:
        raise AssertionError(f"Excluded missing-video sequences leaked into inference: {leak}")
    logger.info("Inference records=%d require_video=%s export_mode=%s", len(records), cfg.get("data", {}).get("require_video", False), cfg.get("postprocess", {}).get("export_mode"))
    out_dir = Path(args.output_dir)
    chunk = int(cfg.get("data", {}).get("chunk_frames", 96))
    fps = int(cfg.get("fps", 10))
    with torch.no_grad():
        for rec in records:
            total = max(rec.max_label_frame + 1, int(round(rec.duration_sec * fps)))
            annotations = []
            for start in range(0, total, chunk):
                n = min(chunk, total - start)
                audio = None
                if bool(cfg.get("data", {}).get("use_audio_cache", cfg.get("audio", {}).get("use_cache", False))):
                    audio_root = Path(cfg.get("data", {}).get("audio_cache_root", cfg["audio_cache_root"]))
                    audio = load_audio_cache_segment(audio_root, rec.split_dir, rec.sequence, start, n)
                if audio is None:
                    audio = extract_features_for_segment(rec.audio_path, start, n, cfg)
                audio = audio.unsqueeze(0).to(device)
                visual_pack = load_visual_cache_segment(
                    rec.visual_cache_path,
                    start,
                    n,
                    expected_channels=int(cfg.get("visual", {}).get("heatmap_channels", 24)),
                    visual_cfg=cfg.get("visual", {}),
                )
                outputs = model(
                    audio,
                    visual_pack["visual"].unsqueeze(0).to(device),
                    visual_pack["visual_mask"].unsqueeze(0).to(device),
                    visual_pack["visual_tokens"].unsqueeze(0).to(device),
                    visual_pack["visual_token_mask"].unsqueeze(0).to(device),
                    visual_pack["heatmap_embedding"].unsqueeze(0).to(device),
                )
                annotations.extend(outputs_to_annotations(outputs, start_frame=start, cfg=cfg))
            path = out_dir / f"{rec.sequence}.json"
            write_json(path, annotations)
            logger.info("Wrote %s (%d annotations)", path, len(annotations))
    summary = validate_dir(out_dir)
    if not summary["valid"]:
        raise SystemExit(f"JSON validation failed: {summary}")


if __name__ == "__main__":
    main()
