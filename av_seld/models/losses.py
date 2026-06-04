from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(2, prob.ndim))
    inter = (prob * target).sum(dim=dims)
    denom = prob.sum(dim=dims) + target.sum(dim=dims)
    active = target.amax(dim=dims).gt(0)
    loss = 1.0 - (2.0 * inter + eps) / (denom + eps)
    return loss[active].mean() if active.any() else logits.sum() * 0.0


def asymmetric_activity_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: torch.Tensor,
    gamma_pos: float = 0.0,
    gamma_neg: float = 2.0,
    negative_clip: float = 0.05,
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    pos_prob = prob.clamp(1e-6, 1.0 - 1e-6)
    neg_prob = (1.0 - prob + float(negative_clip)).clamp(max=1.0).clamp(1e-6, 1.0)
    pos = -target * torch.log(pos_prob) * pos_weight.view(1, 1, -1)
    neg = -(1.0 - target) * torch.log(neg_prob)
    if gamma_pos > 0:
        pos = pos * (1.0 - pos_prob).pow(float(gamma_pos))
    if gamma_neg > 0:
        neg = neg * (1.0 - neg_prob).pow(float(gamma_neg))
    return (pos + neg).mean()


def map_activity_logits(map_logits: torch.Tensor) -> torch.Tensor:
    flat = map_logits.flatten(-2)
    return torch.logsumexp(flat, dim=-1) - torch.log(
        torch.tensor(float(flat.shape[-1]), device=flat.device, dtype=flat.dtype)
    )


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
    corr = (pred * target).sum(dim=-1) / (pred_norm * target_norm).clamp_min(eps)
    corr = torch.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
    valid = (mask.flatten(2).amax(dim=-1) > 0) & (target.square().sum(dim=-1) > eps)
    if valid.any():
        return 1.0 - corr[valid].mean()
    return pred.sum() * 0.0


def balanced_peak_bce(logits: torch.Tensor, target: torch.Tensor, neg_weight: float = 0.05, hard_negative_fraction: float = 0.02) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pos = target.gt(0.5)
    neg = ~pos
    pos_loss = raw[pos].mean() if pos.any() else raw.sum() * 0.0
    if neg.any():
        with torch.no_grad():
            prob = torch.sigmoid(logits[neg])
            k = max(1, int(float(hard_negative_fraction) * prob.numel()))
            idx = torch.topk(prob, k=min(k, prob.numel())).indices
        neg_loss = raw[neg][idx].mean()
    else:
        neg_loss = raw.sum() * 0.0
    return pos_loss + float(neg_weight) * neg_loss


def spatial_distribution_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    active = target.amax(dim=(-1, -2)).gt(0)
    if not active.any():
        return logits.sum() * 0.0
    logits_active = logits[active].flatten(1)
    target_active = target[active].flatten(1).clamp_min(0.0)
    target_dist = target_active / target_active.sum(dim=-1, keepdim=True).clamp_min(eps)
    return -(target_dist * F.log_softmax(logits_active, dim=-1)).sum(dim=-1).mean()


def softargmax_centroid(prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b, t, c, h, w = prob.shape
    dev = prob.device
    dtype = prob.dtype
    p = prob.clamp_min(0.0)
    mass = p.sum(dim=(-1, -2)).clamp_min(eps)

    x01 = (torch.arange(w, device=dev, dtype=dtype) + 0.5) / float(w)
    theta = x01 * (2.0 * torch.pi)
    sin_mean = (p * torch.sin(theta).view(1, 1, 1, 1, w)).sum(dim=(-1, -2)) / mass
    cos_mean = (p * torch.cos(theta).view(1, 1, 1, 1, w)).sum(dim=(-1, -2)) / mass
    angle = torch.atan2(sin_mean, cos_mean)
    angle = torch.where(angle < 0, angle + 2.0 * torch.pi, angle)
    px = angle / (2.0 * torch.pi)

    y01 = (torch.arange(h, device=dev, dtype=dtype) + 0.5) / float(h)
    py = (p * y01.view(1, 1, 1, h, 1)).sum(dim=(-1, -2)) / mass
    return torch.stack([px, py], dim=-1)


def circular_centroid_loss(prob: torch.Tensor, target_centroid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = softargmax_centroid(prob)
    return circular_xy_loss(pred, target_centroid, mask)


def circular_xy_loss(pred_xy: torch.Tensor, target_centroid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = pred_xy
    target = target_centroid.to(pred.device, pred.dtype)
    mask = mask.to(pred.device, pred.dtype)
    dx = torch.abs(pred[..., 0] - target[..., 0])
    dx = torch.minimum(dx, 1.0 - dx)
    dy = torch.abs(pred[..., 1] - target[..., 1])
    return ((dx + dy) * mask).sum() / mask.sum().clamp_min(1.0)


def _circular_std(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    theta = x * (2.0 * torch.pi)
    m = mask.to(x.dtype)
    denom = m.sum().clamp_min(1.0)
    sin_mean = (torch.sin(theta) * m).sum() / denom
    cos_mean = (torch.cos(theta) * m).sum() / denom
    mean = torch.atan2(sin_mean, cos_mean)
    mean = torch.where(mean < 0, mean + 2.0 * torch.pi, mean)
    mean_x = mean / (2.0 * torch.pi)
    dx = torch.abs(x - mean_x)
    dx = torch.minimum(dx, 1.0 - dx)
    return torch.sqrt((dx.square() * m).sum() / denom + eps)


def masked_coord_dynamics_loss(pred_xy: torch.Tensor, target_centroid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    target = target_centroid.to(pred_xy.device, pred_xy.dtype)
    mask = mask.to(pred_xy.device).bool()
    losses: list[torch.Tensor] = []
    b, _, c, _ = pred_xy.shape
    for bi in range(b):
        for ci in range(c):
            m = mask[bi, :, ci]
            if int(m.sum().detach().cpu()) < 3:
                continue
            pred = pred_xy[bi, :, ci]
            tgt = target[bi, :, ci]
            pred_x_std = _circular_std(pred[:, 0], m)
            tgt_x_std = _circular_std(tgt[:, 0], m)
            pred_y_std = pred[m, 1].std(unbiased=False)
            tgt_y_std = tgt[m, 1].std(unbiased=False)
            losses.append(F.relu(tgt_x_std - pred_x_std) + F.relu(tgt_y_std - pred_y_std))
    if not losses:
        return pred_xy.sum() * 0.0
    return torch.stack(losses).mean()


class SAILoss(nn.Module):
    def __init__(self, cfg: dict, pos_weight: torch.Tensor | None = None):
        super().__init__()
        self.weights = cfg.get("loss", {})
        num_classes = int(cfg.get("num_classes", 13))
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.ones(num_classes))

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        dev = outputs["activity_logits"].device
        act_t = batch["activity"].to(dev)
        energy_t = batch["energy"].to(dev)
        peak_t = batch["peak"].to(dev)
        dist_t = batch["distance"].to(dev)
        dist_mask = batch["distance_mask"].to(dev)

        if bool(self.weights.get("activity_asymmetric", False)):
            activity = asymmetric_activity_loss(
                outputs["activity_logits"],
                act_t,
                self.pos_weight.to(dev),
                gamma_pos=float(self.weights.get("activity_gamma_pos", 0.0)),
                gamma_neg=float(self.weights.get("activity_gamma_neg", 2.0)),
                negative_clip=float(self.weights.get("activity_negative_clip", 0.05)),
            )
        else:
            activity = F.binary_cross_entropy_with_logits(
                outputs["activity_logits"],
                act_t,
                pos_weight=self.pos_weight.to(dev),
            )
        activity_prob = torch.sigmoid(outputs["activity_logits"])
        activity_fp = (activity_prob * (1.0 - act_t)).sum() / (1.0 - act_t).sum().clamp_min(1.0)
        map_activity = F.binary_cross_entropy_with_logits(
            map_activity_logits(outputs["energy_logits"]),
            act_t,
            pos_weight=self.pos_weight.to(dev),
        )

        active_map = energy_t.amax(dim=(-1, -2), keepdim=True).gt(0).float()
        pos_w = float(self.weights.get("energy_positive_weight", 18.0))
        neg_w = float(self.weights.get("energy_active_negative_weight", 0.08))
        silent_w = float(self.weights.get("energy_silent_weight", 0.01))
        energy_weight = torch.where(
            energy_t > 0,
            torch.full_like(energy_t, pos_w),
            torch.full_like(energy_t, neg_w),
        )
        energy_weight = torch.where(active_map > 0, energy_weight, torch.full_like(energy_weight, silent_w))
        energy_bce = (F.binary_cross_entropy_with_logits(outputs["energy_logits"], energy_t, reduction="none") * energy_weight).sum()
        energy_bce = energy_bce / energy_weight.sum().clamp_min(1.0)

        energy_prob = torch.sigmoid(outputs["energy_logits"])
        if active_map.sum() > 0:
            energy_l1 = F.smooth_l1_loss(energy_prob * active_map, energy_t * active_map)
        else:
            energy_l1 = F.smooth_l1_loss(energy_prob, energy_t)
        inactive_class_mask = energy_t.amax(dim=(-1, -2), keepdim=True).le(0).float()
        inactive_energy = (energy_prob * inactive_class_mask).sum() / inactive_class_mask.expand_as(energy_prob).sum().clamp_min(1.0)

        dice = soft_dice_loss(outputs["energy_logits"], energy_t)
        energy_ce = spatial_distribution_loss(outputs["energy_logits"], energy_t)
        pearson_w = float(self.weights.get("pearson", 0.0))
        pearson = pearson_loss(energy_prob, energy_t, active_map) if pearson_w > 0 else energy_t.sum() * 0.0
        peak = balanced_peak_bce(
            outputs["peak_logits"],
            peak_t,
            neg_weight=float(self.weights.get("peak_neg_weight", 0.05)),
            hard_negative_fraction=float(self.weights.get("peak_hard_negative_fraction", 0.02)),
        )
        peak_ce = spatial_distribution_loss(outputs["peak_logits"], peak_t)
        pred_dist = F.softplus(outputs["distance_raw"])
        if dist_mask.sum() > 0:
            distance = F.smooth_l1_loss(pred_dist[dist_mask > 0], dist_t[dist_mask > 0])
        else:
            distance = pred_dist.sum() * 0.0
        centroid_w = float(self.weights.get("centroid", 0.0))
        dynamics_w = float(self.weights.get("coord_dynamics", 0.0))
        if centroid_w > 0 and "centroid" in batch and "centroid_mask" in batch:
            if "coord_xy" in outputs:
                centroid = circular_xy_loss(outputs["coord_xy"], batch["centroid"], batch["centroid_mask"])
                coord_dynamics = (
                    masked_coord_dynamics_loss(outputs["coord_xy"], batch["centroid"], batch["centroid_mask"])
                    if dynamics_w > 0
                    else energy_prob.sum() * 0.0
                )
            else:
                centroid = circular_centroid_loss(energy_prob, batch["centroid"], batch["centroid_mask"])
                coord_dynamics = energy_prob.sum() * 0.0
        else:
            centroid = energy_prob.sum() * 0.0
            coord_dynamics = energy_prob.sum() * 0.0
        if energy_prob.shape[1] > 1:
            smoothness = (energy_prob[:, 1:] - energy_prob[:, :-1]).abs().mean()
        else:
            smoothness = energy_prob.sum() * 0.0

        loss = (
            float(self.weights.get("activity", 0.5)) * activity
            + float(self.weights.get("activity_fp", 0.0)) * activity_fp
            + float(self.weights.get("map_activity", 0.0)) * map_activity
            + float(self.weights.get("energy", 6.0)) * (energy_bce + energy_l1)
            + float(self.weights.get("energy_ce", 0.0)) * energy_ce
            + float(self.weights.get("inactive_energy", 0.0)) * inactive_energy
            + float(self.weights.get("dice", 1.5)) * dice
            + pearson_w * pearson
            + float(self.weights.get("peak", 2.0)) * peak
            + float(self.weights.get("peak_ce", 0.0)) * peak_ce
            + float(self.weights.get("distance", 0.3)) * distance
            + centroid_w * centroid
            + dynamics_w * coord_dynamics
            + float(self.weights.get("smoothness", 0.02)) * smoothness
        )
        loss = torch.nan_to_num(loss, nan=1e4, posinf=1e4, neginf=1e4)
        metrics = {
            "loss": float(loss.detach().cpu()),
            "activity": float(activity.detach().cpu()),
            "activity_fp": float(activity_fp.detach().cpu()),
            "map_activity": float(map_activity.detach().cpu()),
            "energy": float((energy_bce + energy_l1).detach().cpu()),
            "energy_ce": float(energy_ce.detach().cpu()),
            "inactive_energy": float(inactive_energy.detach().cpu()),
            "dice": float(dice.detach().cpu()),
            "pearson": float(pearson.detach().cpu()),
            "peak": float(peak.detach().cpu()),
            "peak_ce": float(peak_ce.detach().cpu()),
            "distance": float(distance.detach().cpu()),
            "centroid": float(centroid.detach().cpu()),
            "coord_dynamics": float(coord_dynamics.detach().cpu()),
            "smoothness": float(smoothness.detach().cpu()),
        }
        return loss, metrics
