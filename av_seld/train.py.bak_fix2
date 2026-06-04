from __future__ import annotations

import argparse
import csv
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from av_seld.data.collate import collate_batch
from av_seld.data.dataset import SAISELDSequenceDataset, load_exclusion_list, scan_sequence_inventory, sequence_key, write_missing_video_exclusion_files
from av_seld.models import build_model
from av_seld.models.losses import SAILoss
from av_seld.utils.checkpoint import load_checkpoint, save_checkpoint
from av_seld.utils.config import apply_overrides, load_config, save_config
from av_seld.utils.logging import setup_logging
from av_seld.utils.seed import seed_everything


def make_run_dir(cfg: dict) -> Path:
    root = Path(cfg["experiments_root"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = root / f"{stamp}_{cfg.get('run_name', 'av_sai_conformer')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def move_batch(batch: dict, device: torch.device) -> dict:
    out = dict(batch)
    for key in [
        "audio",
        "visual",
        "visual_mask",
        "visual_tokens",
        "visual_token_mask",
        "visual_token_confidence",
        "heatmap_embedding",
        "frame_indices",
        "activity",
        "energy",
        "peak",
        "distance",
        "distance_mask",
    ]:
        out[key] = batch[key].to(device, non_blocking=True)
    return out


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, criterion: SAILoss, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(
            batch["audio"],
            batch["visual"],
            batch["visual_mask"],
            batch.get("visual_tokens"),
            batch.get("visual_token_mask"),
            batch.get("heatmap_embedding"),
        )
        _, metrics = criterion(outputs, batch)
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + value
        count += 1
    return {f"val_{k}": v / max(1, count) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--loss_profile", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_sequences", type=int, default=None)
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.loss_profile:
        from av_seld.utils.config import apply_loss_profile

        cfg = apply_loss_profile(cfg, args.loss_profile)
    cfg = apply_overrides(cfg, args.set)
    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)
        cfg.setdefault("train", {})["max_train_steps"] = None
    if args.max_steps is not None:
        cfg.setdefault("train", {})["max_train_steps"] = int(args.max_steps)
    if args.run_name:
        cfg["run_name"] = args.run_name
    if args.max_sequences is not None:
        cfg.setdefault("train", {})["train_max_sequences"] = int(args.max_sequences)
        cfg.setdefault("train", {}).setdefault("val_max_sequences", int(args.max_sequences))
    seed_everything(int(cfg.get("seed", 1337)))
    run_dir = make_run_dir(cfg)
    train_start_time = time.time()
    logger = setup_logging(run_dir / "train.log")
    save_config(cfg, run_dir / "config_resolved.yaml")
    logger.info("Run directory: %s", run_dir)
    logger.info("require_video = %s", cfg.get("data", {}).get("require_video", False))
    logger.info("require_visual_cache = %s", cfg.get("data", {}).get("require_visual_cache", False))
    logger.info("loss_profile = %s", cfg.get("loss_profile", "inline"))
    logger.info("augmentation enabled = %s | params = %s", cfg.get("augment", {}).get("enabled", True), cfg.get("augment", {}))
    logger.info("postprocess export_mode = %s", cfg.get("postprocess", {}).get("export_mode", "topk_points_only"))
    logger.info("audio_cache enabled = %s root=%s", cfg.get("data", {}).get("use_audio_cache", cfg.get("audio", {}).get("use_cache", False)), cfg.get("data", {}).get("audio_cache_root", cfg.get("audio_cache_root")))
    logger.info("visual_cache enabled = %s root=%s", cfg.get("data", {}).get("use_visual_cache", True), cfg.get("data", {}).get("visual_cache_root", cfg.get("visual_cache_root")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        logger.info("GPU: %s", torch.cuda.get_device_name(device))
    inventory = scan_sequence_inventory(cfg)
    write_missing_video_exclusion_files(cfg, inventory)
    logger.info("total audio sequences = %d", inventory.get("total_audio_sequences", 0))
    logger.info("total video sequences = %d", inventory.get("total_video_sequences", 0))
    logger.info("total label sequences = %d", inventory.get("total_label_sequences", 0))
    logger.info("missing visual cache sequences = %d", len(inventory.get("missing_visual_cache_sequences", [])))
    logger.info("visual cache root detected = %s", inventory.get("visual_cache_root"))
    train_max_sequences = cfg.get("train", {}).get("train_max_sequences")
    val_max_sequences = cfg.get("train", {}).get("val_max_sequences")
    train_ds = SAISELDSequenceDataset(cfg, "train", training=True, max_sequences=int(train_max_sequences) if train_max_sequences is not None else None)
    val_ds = SAISELDSequenceDataset(cfg, "test", training=False, max_sequences=int(val_max_sequences) if val_max_sequences is not None else None)
    exclusions = load_exclusion_list(cfg)
    train_keys = {sequence_key(r.split_dir, r.sequence) for r in train_ds.records}
    val_keys = {sequence_key(r.split_dir, r.sequence) for r in val_ds.records}
    leak = sorted(exclusions & (train_keys | val_keys))
    if bool(cfg.get("data", {}).get("require_video", False)) and leak:
        raise AssertionError(f"Excluded missing-video sequences leaked into dataloaders: {leak}")
    logger.info("no missing-video sequence is used by train/val/test dataloader")
    logger.info("excluded missing video sequences = %d", len(exclusions))
    exclusion_cfg = cfg.get("data", {}).get("exclusion_list")
    exclusion_path = Path(exclusion_cfg) if exclusion_cfg else None
    if exclusion_path is not None and exclusion_path.exists() and exclusion_path.is_file():
        shutil.copy2(exclusion_path, run_dir / "excluded_missing_video_sequences.txt")
    for item in sorted(exclusions):
        logger.info("excluded sequence: %s reason=missing_video", item)
    logger.info("effective train sequences = %d", len(train_ds.records))
    logger.info("effective val/test sequences = %d", len(val_ds.records))
    sample = train_ds[0]
    token_conf = sample.get("visual_token_confidence")
    token_mask = sample.get("visual_token_mask")
    avg_conf = float(token_conf[token_mask].mean()) if token_conf is not None and token_mask is not None and token_mask.any() else 0.0
    missing_ratio = 1.0 - float(sample["visual_mask"].float().mean())
    logger.info(
        "visual sample shapes: heatmap=%s heatmap_embedding=%s tokens=%s token_mask=%s missing_ratio=%.4f avg_token_confidence=%.4f fusion=%s",
        tuple(sample["visual"].shape),
        tuple(sample.get("heatmap_embedding", torch.empty(0)).shape),
        tuple(sample.get("visual_tokens", torch.empty(0)).shape),
        tuple(sample.get("visual_token_mask", torch.empty(0)).shape),
        missing_ratio,
        avg_conf,
        cfg.get("model", {}).get("fusion", "gated_cross_attention"),
    )
    num_workers = int(cfg.get("data", {}).get("num_workers", 2))
    loader_kwargs = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(cfg.get("data", {}).get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(cfg.get("data", {}).get("prefetch_factor", 2))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.get("train", {}).get("batch_size", 2)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_batch,
    )
    model = build_model(cfg).to(device)
    criterion = SAILoss(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"].get("lr", 2e-4)), weight_decay=float(cfg["train"].get("weight_decay", 0.01)))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"].get("amp", True)) and device.type == "cuda")
    resume = args.resume or cfg.get("train", {}).get("resume")
    start_epoch = 0
    global_step = 0
    if resume:
        ckpt = load_checkpoint(resume, model, opt, map_location=device)
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("step", 0))
        logger.info("Resumed from %s", resume)

    metrics_path = run_dir / "metrics.csv"
    best_val = float("inf")
    best_energy = float("inf")
    best_pearson = float("inf")
    best_composite = float("inf")
    max_steps = cfg.get("train", {}).get("max_train_steps")
    max_steps = int(max_steps) if max_steps is not None else None
    epochs = int(cfg["train"].get("epochs", 30))
    log_every = int(cfg["train"].get("log_every", 20))
    grad_clip = float(cfg["train"].get("grad_clip", 1.0))
    fieldnames = [
        "epoch",
        "step",
        "split",
        "loss",
        "activity",
        "energy",
        "dice",
        "pearson",
        "peak",
        "distance",
        "smoothness",
        "lr",
        "data_time",
        "step_time",
        "epoch_time",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for epoch in range(start_epoch, epochs):
            epoch_start_time = time.time()
            model.train()
            iterator = iter(train_loader)
            steps_this_epoch = 0
            target_steps = max_steps if max_steps is not None else len(train_loader)
            last_step_end = time.time()
            while steps_this_epoch < target_steps:
                fetch_start = time.time()
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
                data_time = time.time() - fetch_start
                step_start = time.time()
                batch = move_batch(batch, device)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                    outputs = model(
                        batch["audio"],
                        batch["visual"],
                        batch["visual_mask"],
                        batch.get("visual_tokens"),
                        batch.get("visual_token_mask"),
                        batch.get("heatmap_embedding"),
                    )
                    if not all(torch.isfinite(v).all() for v in outputs.values()):
                        logger.warning("non-finite model output at step=%d; skipping batch", global_step + 1)
                        opt.zero_grad(set_to_none=True)
                        continue
                    loss, metrics = criterion(outputs, batch)
                if not torch.isfinite(loss):
                    logger.warning("non-finite loss at step=%d; skipping batch", global_step + 1)
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                skip_step = False
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    if not torch.isfinite(total_norm):
                        logger.warning("non-finite grad norm at step=%d; skipping optimizer step", global_step + 1)
                        skip_step = True
                if skip_step:
                    opt.zero_grad(set_to_none=True)
                    scaler.update()
                    continue
                scaler.step(opt)
                scaler.update()
                global_step += 1
                steps_this_epoch += 1
                step_time = time.time() - step_start
                last_step_end = time.time()
                writer.writerow(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "split": "train",
                        **metrics,
                        "lr": opt.param_groups[0]["lr"],
                        "data_time": data_time,
                        "step_time": step_time,
                        "epoch_time": "",
                    }
                )
                f.flush()
                if global_step % log_every == 0 or log_every == 1:
                    logger.info(
                        "epoch=%d step=%d loss=%.4f act=%.4f energy=%.4f peak=%.4f data_time=%.3fs step_time=%.3fs lr=%.3g",
                        epoch,
                        global_step,
                        metrics["loss"],
                        metrics["activity"],
                        metrics["energy"],
                        metrics["peak"],
                        data_time,
                        step_time,
                        opt.param_groups[0]["lr"],
                    )
                if max_steps is not None and global_step >= max_steps:
                    break
            val_metrics = validate(model, val_loader, criterion, device)
            epoch_time = time.time() - epoch_start_time
            logger.info(
                "epoch=%d val_loss=%.4f val_energy=%.4f val_peak=%.4f val_pearson_loss=%.4f val_distance=%.4f epoch_time_sec=%.1f",
                epoch,
                val_metrics.get("val_loss", 0.0),
                val_metrics.get("val_energy", 0.0),
                val_metrics.get("val_peak", 0.0),
                val_metrics.get("val_pearson", 0.0),
                val_metrics.get("val_distance", 0.0),
                epoch_time,
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "split": "val",
                    "loss": val_metrics.get("val_loss", 0.0),
                    "activity": val_metrics.get("val_activity", 0.0),
                    "energy": val_metrics.get("val_energy", 0.0),
                    "dice": val_metrics.get("val_dice", 0.0),
                    "pearson": val_metrics.get("val_pearson", 0.0),
                    "peak": val_metrics.get("val_peak", 0.0),
                    "distance": val_metrics.get("val_distance", 0.0),
                    "smoothness": val_metrics.get("val_smoothness", 0.0),
                    "lr": opt.param_groups[0]["lr"],
                    "data_time": "",
                    "step_time": "",
                    "epoch_time": epoch_time,
                }
            )
            save_checkpoint(run_dir / "last.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
            val_loss = val_metrics.get("val_loss", float("inf"))
            val_energy = val_metrics.get("val_energy", float("inf"))
            val_pearson = val_metrics.get("val_pearson", float("inf"))
            composite = (
                val_energy
                + val_metrics.get("val_peak", 0.0)
                + 0.5 * val_pearson
                + 0.25 * val_metrics.get("val_distance", 0.0)
            )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(run_dir / "best_loss.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
                save_checkpoint(run_dir / "best_map.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
                save_checkpoint(run_dir / "best.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
                save_checkpoint(run_dir / "best_total_loss.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
            if val_energy < best_energy:
                best_energy = val_energy
                save_checkpoint(run_dir / "best_energy.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
            if val_pearson < best_pearson:
                best_pearson = val_pearson
                save_checkpoint(run_dir / "best_pearson.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
            if composite < best_composite:
                best_composite = composite
                save_checkpoint(run_dir / "best_composite.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
                logger.info("new best composite=%.4f", best_composite)
            if max_steps is not None and global_step >= max_steps:
                break
    elapsed = time.time() - train_start_time
    if device.type == "cuda":
        logger.info("peak_gpu_memory_mb = %.1f", torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    logger.info("training_time_sec = %.1f", elapsed)
    logger.info("Training complete. Best val loss %.4f", best_val)
    print(run_dir)


if __name__ == "__main__":
    main()
