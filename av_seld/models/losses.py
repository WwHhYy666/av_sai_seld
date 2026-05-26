from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(2, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-3) -> torch.Tensor:
    if mask is None:
        mask = target.amax(dim=(-1, -2), keepdim=True).gt(0).float()
    pred = pred * mask
    target = target * mask
    if mask.sum() <= 0:
        return pred.sum() * 0.0
    pred = pred.flatten(2)
    target = target.flatten(2)
    pred = pred - pred.mean(dim=-1, keepdim=True)
    target = target - target.mean(dim=-1, keepdim=True)
    pred_norm = torch.sqrt(pred.square().sum(dim=-1) + eps)
    target_norm = torch.sqrt(target.square().sum(dim=-1) + eps)
    denom = (pred_norm * target_norm).clamp_min(eps)
    corr = (pred * target).sum(dim=-1) / denom
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
    valid = (mask.flatten(2).amax(dim=-1) > 0) & (target.square().sum(dim=-1) > eps)
    if valid.any():
        return 1.0 - corr[valid].mean()
    return pred.sum() * 0.0


def centernet_focal_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0) -> torch.Tensor:
    pred = torch.sigmoid(logits).clamp(1e-4, 1.0 - 1e-4)
    pos = target.eq(1.0).float()
    neg = target.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target, beta)
    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, alpha) * neg_weights * neg
    # The SAI maps are extremely sparse; normalizing only by positive peaks
    # makes the negative heatmap term dominate early smoke runs.
    denom = torch.tensor(float(target.numel()), device=target.device, dtype=target.dtype).clamp_min(1.0)
    return (pos_loss.sum() + neg_loss.sum()) / denom


class SAILoss(nn.Module):
    def __init__(self, cfg: dict, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.weights = cfg.get("loss", {})
        self.distance_scale_cm = float(cfg.get("model", {}).get("distance_scale_cm", 500.0))
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.ones(int(cfg.get("num_classes", 13))))

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        act_t = batch["activity"].to(outputs["activity_logits"].device)
        energy_t = batch["energy"].to(outputs["energy_logits"].device)
        peak_t = batch["peak"].to(outputs["peak_logits"].device)
        dist_t = batch["distance"].to(outputs["distance_raw"].device)
        dist_mask = batch["distance_mask"].to(outputs["distance_raw"].device)

        activity = F.binary_cross_entropy_with_logits(outputs["activity_logits"], act_t, pos_weight=self.pos_weight.to(act_t.device))
        active_map = energy_t.amax(dim=(-1, -2), keepdim=True).gt(0).float()
        positive_weight = float(self.weights.get("energy_positive_weight", 12.0))
        active_negative_weight = float(self.weights.get("energy_active_negative_weight", 0.15))
        silent_weight = float(self.weights.get("energy_silent_weight", 0.02))
        energy_weight = torch.where(
            energy_t > 0,
            torch.full_like(energy_t, positive_weight),
            torch.full_like(energy_t, active_negative_weight),
        )
        energy_weight = torch.where(active_map > 0, energy_weight, torch.full_like(energy_weight, silent_weight))
        energy_bce_raw = F.binary_cross_entropy_with_logits(outputs["energy_logits"], energy_t, reduction="none")
        energy_bce = (energy_bce_raw * energy_weight).sum() / energy_weight.sum().clamp_min(1.0)
        if active_map.sum() > 0:
            energy_l1 = F.smooth_l1_loss(torch.sigmoid(outputs["energy_logits"]) * active_map, energy_t * active_map)
        else:
            energy_l1 = F.smooth_l1_loss(torch.sigmoid(outputs["energy_logits"]), energy_t)
        dice = soft_dice_loss(outputs["energy_logits"], energy_t)
        pearson_weight = float(self.weights.get("pearson", 0.0))
        pearson = pearson_loss(torch.sigmoid(outputs["energy_logits"]), energy_t, active_map) if pearson_weight > 0 else energy_t.sum() * 0.0
        peak = centernet_focal_loss(
            outputs["peak_logits"],
            peak_t,
            alpha=float(self.weights.get("focal_alpha", 2.0)),
            beta=float(self.weights.get("focal_beta", 4.0)),
        )
        pred_dist = F.softplus(outputs["distance_raw"])
        if dist_mask.sum() > 0:
            distance = F.smooth_l1_loss(pred_dist[dist_mask > 0], dist_t[dist_mask > 0])
        else:
            distance = pred_dist.sum() * 0.0
        energy_prob = torch.sigmoid(outputs["energy_logits"])
        if energy_prob.shape[1] > 1:
            smoothness = (energy_prob[:, 1:] - energy_prob[:, :-1]).abs().mean()
        else:
            smoothness = energy_prob.sum() * 0.0
        loss = (
            float(self.weights.get("activity", 1.0)) * activity
            + float(self.weights.get("energy", 5.0)) * (energy_bce + energy_l1)
            + float(self.weights.get("dice", 1.0)) * dice
            + pearson_weight * pearson
            + float(self.weights.get("peak", 2.0)) * peak
            + float(self.weights.get("distance", 0.2)) * distance
            + float(self.weights.get("smoothness", 0.05)) * smoothness
        )
        loss = torch.nan_to_num(loss, nan=1e4, posinf=1e4, neginf=1e4)
        metrics = {
            "loss": float(loss.detach().cpu()),
            "activity": float(activity.detach().cpu()),
            "energy": float((energy_bce + energy_l1).detach().cpu()),
            "dice": float(dice.detach().cpu()),
            "pearson": float(pearson.detach().cpu()),
            "peak": float(peak.detach().cpu()),
            "distance": float(distance.detach().cpu()),
            "smoothness": float(smoothness.detach().cpu()),
        }
        return loss, metrics
