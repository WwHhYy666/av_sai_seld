from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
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
        "centroid",
        "centroid_mask",
    ]:
        out[key] = batch[key].to(device, non_blocking=True)
    return out


def estimate_activity_pos_weight(cfg: dict, dataset: SAISELDSequenceDataset, logger) -> tuple[torch.Tensor, torch.Tensor | None]:
    loss_cfg = cfg.get("loss", {})
    mode = str(loss_cfg.get("activity_pos_weight", "none")).lower()
    num_classes = int(cfg.get("num_classes", 13))
    if mode not in {"auto", "balanced"}:
        return torch.ones(num_classes), None

    pos_frames = np.zeros(num_classes, dtype=np.float64)
    total_frames = 0
    data_cfg = cfg.get("data", {})
    cache_root = data_cfg.get("label_cache_root")
    max_points = int(data_cfg.get("max_label_points_per_instance", 384))
    for record in dataset.records:
        n_frames = max(record.max_label_frame + 1, int(round(record.duration_sec * int(cfg.get("fps", 10)))))
        total_frames += n_frames
        cache_path = None
        if cache_root:
            from av_seld.data.labels import sparse_label_cache_path

            cache_path = sparse_label_cache_path(Path(cache_root).expanduser(), record.split_dir, record.sequence, max_points)
        if cache_path is not None and cache_path.exists():
            obj = torch.load(cache_path, map_location="cpu")
            frames = obj["frames"].numpy()
            cats = obj["category_ids"].numpy()
            for c in range(num_classes):
                pos_frames[c] += np.unique(frames[cats == c]).size
        else:
            from av_seld.data.labels import load_label_sequence

            label_seq = load_label_sequence(record.label_path, max_points)
            by_class = [set() for _ in range(num_classes)]
            for frame, instances in label_seq.instances_by_frame.items():
                for inst in instances:
                    if 0 <= inst.category_id < num_classes:
                        by_class[inst.category_id].add(frame)
            for c in range(num_classes):
                pos_frames[c] += len(by_class[c])

    raw = (float(total_frames) - pos_frames) / np.maximum(pos_frames, 1.0)
    max_w = float(loss_cfg.get("activity_pos_weight_max", 12.0))
    weights = np.clip(np.sqrt(raw), 1.0, max_w).astype(np.float32)
    prior_min = float(loss_cfg.get("activity_prior_min", 0.01))
    positive_rate = np.clip(pos_frames / max(1.0, float(total_frames)), prior_min, 1.0 - prior_min).astype(np.float32)
    logger.info(
        "activity pos_weight auto total_frames=%d pos_frames=%s rates=%s weights=%s",
        total_frames,
        pos_frames.astype(int).tolist(),
        positive_rate.round(5).tolist(),
        weights.round(3).tolist(),
    )
    return torch.from_numpy(weights), torch.from_numpy(positive_rate)


def set_learning_rate(
    optimizer: torch.optim.Optimizer,
    base_lr: float,
    step: int,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        scale = float(step + 1) / float(warmup_steps)
    else:
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        scale = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * float(cosine)
    lr = float(base_lr) * scale
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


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


@torch.no_grad()
def diagnose_raw_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int = 3,
    class_threshold: float = 0.5,
) -> dict[str, object]:
    model.eval()
    top_classes: list[int] = []
    xs: list[int] = []
    ys: list[int] = []
    scores: list[float] = []
    activity_max: list[float] = []
    target_counts: dict[int, int] = {}
    predicted_counts: dict[int, int] = {}
    tp = fp = fn = 0
    visual_energy_delta: list[float] = []
    visual_activity_delta: list[float] = []
    h = w = 0
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        batch = move_batch(batch, device)
        outputs = model(
            batch["audio"],
            batch["visual"],
            batch["visual_mask"],
            batch.get("visual_tokens"),
            batch.get("visual_token_mask"),
            batch.get("heatmap_embedding"),
        )
        energy = torch.sigmoid(outputs["energy_logits"])
        peak = torch.sigmoid(outputs["peak_logits"])
        activity = torch.sigmoid(outputs["activity_logits"])
        score = 0.65 * energy + 0.35 * peak
        b, t, c, h, w = score.shape
        class_max = score.flatten(3).max(dim=-1).values
        class_score = 0.6 * activity + 0.4 * class_max
        top = class_score.argmax(dim=-1)
        target_active = batch["activity"].bool()
        predicted_active = class_score >= float(class_threshold)
        tp += int((predicted_active & target_active).sum().detach().cpu())
        fp += int((predicted_active & ~target_active).sum().detach().cpu())
        fn += int((~predicted_active & target_active).sum().detach().cpu())
        for ci in range(c):
            target_counts[ci] = target_counts.get(ci, 0) + int(target_active[..., ci].sum().detach().cpu())
            predicted_counts[ci] = predicted_counts.get(ci, 0) + int(predicted_active[..., ci].sum().detach().cpu())

        if batch["visual_mask"].any():
            no_visual = model(
                batch["audio"],
                torch.zeros_like(batch["visual"]),
                torch.zeros_like(batch["visual_mask"]),
                torch.zeros_like(batch["visual_tokens"]),
                torch.zeros_like(batch["visual_token_mask"]),
                torch.zeros_like(batch["heatmap_embedding"]),
            )
            visual_energy_delta.append(
                float((torch.sigmoid(outputs["energy_logits"]) - torch.sigmoid(no_visual["energy_logits"])).abs().mean().cpu())
            )
            visual_activity_delta.append(
                float((activity - torch.sigmoid(no_visual["activity_logits"])).abs().mean().cpu())
            )
        flat_score = score.flatten(3)
        for bi in range(b):
            for ti in range(t):
                cls = int(top[bi, ti].detach().cpu())
                arg = int(flat_score[bi, ti, cls].argmax().detach().cpu())
                top_classes.append(cls)
                xs.append(arg % w)
                ys.append(arg // w)
                scores.append(float(flat_score[bi, ti, cls, arg].detach().cpu()))
                activity_max.append(float(activity[bi, ti].max().detach().cpu()))
    if not top_classes:
        return {}
    boundary = [x <= max(1, int(0.06 * w)) or x >= w - 1 - max(1, int(0.06 * w)) for x in xs]
    counts = {str(k): int(v) for k, v in sorted({c: top_classes.count(c) for c in set(top_classes)}.items())}
    target_counts_out = {str(k): int(v) for k, v in sorted(target_counts.items()) if v > 0}
    predicted_counts_out = {str(k): int(v) for k, v in sorted(predicted_counts.items()) if v > 0}
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1e-8, precision + recall)
    return {
        "diag_frames": len(top_classes),
        "raw_top_class_counts": counts,
        "target_active_class_counts": target_counts_out,
        "predicted_active_class_counts": predicted_counts_out,
        "raw_frame_class_precision": float(precision),
        "raw_frame_class_recall": float(recall),
        "raw_frame_class_f1": float(f1),
        "raw_top_class_collapse": float(max(counts.values()) / max(1, len(top_classes))),
        "raw_argmax_unique": int(len(set(zip(xs, ys)))),
        "raw_argmax_x_std": float(np.std(xs)),
        "raw_argmax_y_std": float(np.std(ys)),
        "raw_boundary_fraction": float(np.mean(boundary)),
        "raw_score_mean": float(np.mean(scores)),
        "raw_score_std": float(np.std(scores)),
        "activity_max_mean": float(np.mean(activity_max)),
        "activity_max_std": float(np.std(activity_max)),
        "visual_energy_delta_l1": float(np.mean(visual_energy_delta)) if visual_energy_delta else 0.0,
        "visual_activity_delta_l1": float(np.mean(visual_activity_delta)) if visual_activity_delta else 0.0,
    }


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
    logger.info("effective train chunks per epoch = %d", len(train_ds))
    logger.info("effective validation chunks = %d", len(val_ds))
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
    pos_weight, activity_rate = estimate_activity_pos_weight(cfg, train_ds, logger)
    if activity_rate is not None and bool(cfg.get("loss", {}).get("initialize_activity_bias", True)):
        model.heads.set_activity_prior(activity_rate)
        logger.info("initialized activity-head bias from training class priors")
    criterion = SAILoss(cfg, pos_weight=pos_weight).to(device)
    base_lr = float(cfg["train"].get("lr", 2e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=float(cfg["train"].get("weight_decay", 0.01)))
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
    diagnostics_path = run_dir / "diagnostics.csv"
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
        "activity_fp",
        "map_activity",
        "energy",
        "energy_ce",
        "inactive_energy",
        "dice",
        "pearson",
        "peak",
        "peak_ce",
        "distance",
        "centroid",
        "coord_dynamics",
        "smoothness",
        "lr",
        "data_time",
        "step_time",
        "epoch_time",
    ]
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        diag_fields = [
            "epoch",
            "step",
            "diag_frames",
            "raw_top_class_counts",
            "target_active_class_counts",
            "predicted_active_class_counts",
            "raw_frame_class_precision",
            "raw_frame_class_recall",
            "raw_frame_class_f1",
            "raw_top_class_collapse",
            "raw_argmax_unique",
            "raw_argmax_x_std",
            "raw_argmax_y_std",
            "raw_boundary_fraction",
            "raw_score_mean",
            "raw_score_std",
            "activity_max_mean",
            "activity_max_std",
            "visual_energy_delta_l1",
            "visual_activity_delta_l1",
        ]
        diag_f = diagnostics_path.open("w", newline="", encoding="utf-8")
        diag_writer = csv.DictWriter(diag_f, fieldnames=diag_fields)
        diag_writer.writeheader()
        total_steps = max_steps if max_steps is not None else max(1, epochs * len(train_loader))
        warmup_steps = int(cfg.get("train", {}).get("warmup_steps", 0))
        min_lr_ratio = float(cfg.get("train", {}).get("min_lr_ratio", 0.05))
        early_stop_patience = int(cfg.get("train", {}).get("early_stop_patience", 0))
        validate_every = max(1, int(cfg.get("train", {}).get("validate_every", 1)))
        epochs_without_improvement = 0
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
                set_learning_rate(opt, base_lr, global_step, warmup_steps, total_steps, min_lr_ratio)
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
            should_validate = (
                (epoch + 1) % validate_every == 0
                or epoch + 1 == epochs
                or (max_steps is not None and global_step >= max_steps)
            )
            if not should_validate:
                save_checkpoint(run_dir / "last.ckpt", model, opt, epoch + 1, global_step, {"train_loss": metrics["loss"]}, cfg)
                logger.info("epoch=%d validation skipped (validate_every=%d)", epoch, validate_every)
                continue
            val_metrics = validate(model, val_loader, criterion, device)
            raw_diag = diagnose_raw_predictions(
                model,
                val_loader,
                device,
                max_batches=int(cfg.get("train", {}).get("diagnostic_val_batches", 3)),
                class_threshold=float(cfg.get("train", {}).get("diagnostic_class_threshold", 0.5)),
            )
            epoch_time = time.time() - epoch_start_time
            logger.info(
                "epoch=%d val_loss=%.4f val_energy=%.4f val_peak=%.4f val_pearson_loss=%.4f val_distance=%.4f val_centroid=%.4f epoch_time_sec=%.1f",
                epoch,
                val_metrics.get("val_loss", 0.0),
                val_metrics.get("val_energy", 0.0),
                val_metrics.get("val_peak", 0.0),
                val_metrics.get("val_pearson", 0.0),
                val_metrics.get("val_distance", 0.0),
                val_metrics.get("val_centroid", 0.0),
                epoch_time,
            )
            if raw_diag:
                logger.info(
                    "raw_diag epoch=%d top_classes=%s target_classes=%s pred_classes=%s f1=%.3f collapse=%.3f argmax_unique=%s x_std=%.3f y_std=%.3f boundary=%.3f visual_delta=%.6f",
                    epoch,
                    raw_diag.get("raw_top_class_counts"),
                    raw_diag.get("target_active_class_counts"),
                    raw_diag.get("predicted_active_class_counts"),
                    float(raw_diag.get("raw_frame_class_f1", 0.0)),
                    float(raw_diag.get("raw_top_class_collapse", 1.0)),
                    raw_diag.get("raw_argmax_unique"),
                    float(raw_diag.get("raw_argmax_x_std", 0.0)),
                    float(raw_diag.get("raw_argmax_y_std", 0.0)),
                    float(raw_diag.get("raw_boundary_fraction", 0.0)),
                    float(raw_diag.get("visual_energy_delta_l1", 0.0)),
                )
                diag_writer.writerow(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        **{
                            key: json.dumps(value) if isinstance(value, dict) else value
                            for key, value in raw_diag.items()
                        },
                    }
                )
                diag_f.flush()
            writer.writerow(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "split": "val",
                    "loss": val_metrics.get("val_loss", 0.0),
                    "activity": val_metrics.get("val_activity", 0.0),
                    "activity_fp": val_metrics.get("val_activity_fp", 0.0),
                    "map_activity": val_metrics.get("val_map_activity", 0.0),
                    "energy": val_metrics.get("val_energy", 0.0),
                    "energy_ce": val_metrics.get("val_energy_ce", 0.0),
                    "inactive_energy": val_metrics.get("val_inactive_energy", 0.0),
                    "dice": val_metrics.get("val_dice", 0.0),
                    "pearson": val_metrics.get("val_pearson", 0.0),
                    "peak": val_metrics.get("val_peak", 0.0),
                    "peak_ce": val_metrics.get("val_peak_ce", 0.0),
                    "distance": val_metrics.get("val_distance", 0.0),
                    "centroid": val_metrics.get("val_centroid", 0.0),
                    "coord_dynamics": val_metrics.get("val_coord_dynamics", 0.0),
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
                + 0.5 * val_metrics.get("val_centroid", 0.0)
                + 0.5 * val_metrics.get("val_coord_dynamics", 0.0)
                + float(cfg.get("train", {}).get("composite_classification_weight", 2.0))
                * (1.0 - float(raw_diag.get("raw_frame_class_f1", 0.0)))
                + float(cfg.get("train", {}).get("composite_collapse_weight", 1.0))
                * float(raw_diag.get("raw_top_class_collapse", 1.0))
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
                epochs_without_improvement = 0
                save_checkpoint(run_dir / "best_composite.ckpt", model, opt, epoch + 1, global_step, val_metrics, cfg)
                logger.info("new best composite=%.4f", best_composite)
            else:
                epochs_without_improvement += 1
            if early_stop_patience > 0 and epochs_without_improvement >= early_stop_patience:
                logger.info("early stopping after %d epochs without composite improvement", epochs_without_improvement)
                break
            if max_steps is not None and global_step >= max_steps:
                break
        diag_f.close()
    elapsed = time.time() - train_start_time
    if device.type == "cuda":
        logger.info("peak_gpu_memory_mb = %.1f", torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    logger.info("training_time_sec = %.1f", elapsed)
    logger.info("Training complete. Best val loss %.4f", best_val)
    print(run_dir)


if __name__ == "__main__":
    main()
