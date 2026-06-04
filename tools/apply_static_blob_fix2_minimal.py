#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import re
import textwrap

ROOT = Path.cwd()

def backup(p: Path):
    if p.exists():
        b = p.with_suffix(p.suffix + '.bak_fix2')
        if not b.exists():
            b.write_text(p.read_text(encoding='utf-8'), encoding='utf-8')

def write(path: str, content: str):
    p = ROOT / path
    p.parent.mkdir(parents=True, exist_ok=True)
    backup(p)
    p.write_text(textwrap.dedent(content).lstrip() + '\n', encoding='utf-8')
    print('[write]', p)

def patch(path: str, fn):
    p = ROOT / path
    backup(p)
    old = p.read_text(encoding='utf-8')
    new = fn(old)
    p.write_text(new, encoding='utf-8')
    print('[patch]' if old != new else '[skip]', p)

# 1) keep spatial stats in visual heatmap embedding: [T, 24*8] instead of [T, 24*4]
def patch_visual_builder(s: str) -> str:
    if 'Fix-2: keep spatial information' in s:
        return s
    pat = r'def heatmap_embedding\(heatmaps: np\.ndarray\) -> np\.ndarray:\n    stats = _weighted_stats\(heatmaps\)\n    # Keep compact per-channel max/mean/sum/area: \[T, C\*4\]\.\n    return stats\[\.\.\., :4\]\.reshape\(stats\.shape\[0\], -1\)\.astype\(np\.float32\)\n'
    repl = """def heatmap_embedding(heatmaps: np.ndarray) -> np.ndarray:\n    stats = _weighted_stats(heatmaps)\n    # Fix-2: keep spatial information: max, mean, sum, area, peak_x, peak_y, centroid_x, centroid_y.\n    return stats.reshape(stats.shape[0], -1).astype(np.float32)\n"""
    ns = re.sub(pat, repl, s)
    if ns == s:
        raise RuntimeError('Could not patch heatmap_embedding in build_visual_cache.py')
    return ns
patch('av_seld/scripts/build_visual_cache.py', patch_visual_builder)

# 2) coordinate-basis decoder
write('av_seld/models/decoder.py', r'''
from __future__ import annotations

import torch
from torch import nn


def make_2d_coords(height: int, width: int) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, height)
    x01 = (torch.arange(width, dtype=torch.float32) + 0.5) / float(width)
    yy, xx = torch.meshgrid(y, x01, indexing='ij')
    sinx = torch.sin(xx * 2.0 * torch.pi)
    cosx = torch.cos(xx * 2.0 * torch.pi)
    xlin = xx * 2.0 - 1.0
    return torch.stack([sinx, cosx, yy, xlin], dim=-1).reshape(height * width, 4)


class CoordinateBasisMapHead(nn.Module):
    def __init__(self, d_model: int, num_classes: int, map_height: int, map_width: int, rank: int = 32, dropout: float = 0.1):
        super().__init__()
        self.num_classes = int(num_classes)
        self.map_height = int(map_height)
        self.map_width = int(map_width)
        self.rank = int(rank)
        self.coeff = nn.Sequential(
            nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, self.num_classes * self.rank),
        )
        self.coord_mlp = nn.Sequential(nn.Linear(4, 64), nn.GELU(), nn.Linear(64, self.rank))
        self.class_bias = nn.Parameter(torch.zeros(self.num_classes))
        self.register_buffer('coords', make_2d_coords(self.map_height, self.map_width), persistent=False)
        last = self.coeff[-1]
        if isinstance(last, nn.Linear):
            nn.init.normal_(last.weight, mean=0.0, std=0.01)
            nn.init.zeros_(last.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        b, t, _ = tokens.shape
        coeff = self.coeff(tokens).view(b, t, self.num_classes, self.rank)
        basis = self.coord_mlp(self.coords.to(device=tokens.device, dtype=tokens.dtype)).transpose(0, 1).contiguous()
        y = torch.einsum('btck,kh->btch', coeff, basis)
        y = y + self.class_bias.view(1, 1, self.num_classes, 1)
        return y.view(b, t, self.num_classes, self.map_height, self.map_width)


class DenseSAIDecoder(nn.Module):
    def __init__(self, d_model: int, num_classes: int, map_height: int, map_width: int, dropout: float = 0.1, map_rank: int = 32):
        super().__init__()
        self.activity = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))
        self.energy = CoordinateBasisMapHead(d_model, num_classes, map_height, map_width, rank=map_rank, dropout=dropout)
        self.peak = CoordinateBasisMapHead(d_model, num_classes, map_height, map_width, rank=map_rank, dropout=dropout)
        self.distance = CoordinateBasisMapHead(d_model, num_classes, map_height, map_width, rank=map_rank, dropout=dropout)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            'activity_logits': self.activity(tokens),
            'energy_logits': self.energy(tokens),
            'peak_logits': self.peak(tokens),
            'distance_raw': self.distance(tokens),
        }
''')

def patch_model_ctor(s: str) -> str:
    if 'map_rank=int(model_cfg.get("map_rank", 32))' in s:
        return s
    return s.replace('''            dropout=dropout,\n        )''', '''            dropout=dropout,\n            map_rank=int(model_cfg.get("map_rank", 32)),\n        )''', 1)
patch('av_seld/models/av_sai_transformer.py', patch_model_ctor)

# 3) Append Gaussian target rendering + centroid target override.
labels_append = r'''

# ---------------------------------------------------------------------
# Fix-2 overrides: Gaussian-splatted targets and centroid supervision.
# ---------------------------------------------------------------------

def _fix2_render_points_gaussian(target_map: np.ndarray, pts: np.ndarray, map_height: int, map_width: int, sigma_deg: float = 6.0, radius_deg: float = 18.0) -> None:
    if pts.size == 0:
        return
    xs_grid = (np.arange(map_width, dtype=np.float32) + 0.5) * (360.0 / float(map_width))
    ys_grid = (np.arange(map_height, dtype=np.float32) + 0.5) * (180.0 / float(map_height))
    yy, xx = np.meshgrid(ys_grid, xs_grid, indexing='ij')
    for x, y, v in pts[:, :3].astype(np.float32):
        x = float(np.clip(x, 0.0, 359.0)); y = float(np.clip(y, 0.0, 179.0)); v = float(np.clip(v, 0.0, 1.0))
        dx = np.abs(xx - x); dx = np.minimum(dx, 360.0 - dx)
        d2 = dx * dx + (yy - y) * (yy - y)
        mask = d2 <= radius_deg * radius_deg
        if not np.any(mask):
            xi = int(np.clip(np.floor(x * map_width / 360.0), 0, map_width - 1))
            yi = int(np.clip(np.floor(y * map_height / 180.0), 0, map_height - 1))
            target_map[yi, xi] = max(target_map[yi, xi], v)
        else:
            blob = v * np.exp(-0.5 * d2 / max(1e-6, sigma_deg * sigma_deg))
            np.maximum(target_map, np.where(mask, blob, 0.0), out=target_map)


def _fix2_centroid_from_points(pts: np.ndarray) -> tuple[float, float, float]:
    if pts.size == 0:
        return 0.0, 0.0, 0.0
    w = np.clip(pts[:, 2].astype(np.float32), 0.0, 1.0)
    if float(w.sum()) <= 1e-6:
        w = np.ones_like(w, dtype=np.float32)
    theta = pts[:, 0].astype(np.float32) / 360.0 * (2.0 * np.pi)
    ang = np.arctan2(float((np.sin(theta) * w).sum()), float((np.cos(theta) * w).sum()))
    if ang < 0:
        ang += 2.0 * np.pi
    x01 = float(ang / (2.0 * np.pi))
    y01 = float((pts[:, 1].astype(np.float32) * w).sum() / max(1e-6, float(w.sum())) / 180.0)
    return x01, float(np.clip(y01, 0.0, 1.0)), float(w.sum())


def _fix2_add_centroid(centroid: np.ndarray, centroid_mask: np.ndarray, centroid_mass: np.ndarray, t: int, c: int, pts: np.ndarray) -> None:
    x01, y01, mass = _fix2_centroid_from_points(pts)
    if mass <= 0:
        return
    old = float(centroid_mass[t, c])
    if old <= 0:
        centroid[t, c] = [x01, y01]; centroid_mass[t, c] = mass; centroid_mask[t, c] = 1.0; return
    th0 = float(centroid[t, c, 0]) * 2.0 * np.pi; th1 = x01 * 2.0 * np.pi
    sx = np.sin(th0) * old + np.sin(th1) * mass; cx = np.cos(th0) * old + np.cos(th1) * mass
    th = np.arctan2(sx, cx)
    if th < 0: th += 2.0 * np.pi
    total = old + mass
    centroid[t, c, 0] = float(th / (2.0 * np.pi))
    centroid[t, c, 1] = float((centroid[t, c, 1] * old + y01 * mass) / total)
    centroid_mass[t, c] = total; centroid_mask[t, c] = 1.0


def _fix2_empty_targets(num_frames: int, num_classes: int, map_height: int, map_width: int) -> dict[str, torch.Tensor]:
    z = np.zeros((num_frames, num_classes, map_height, map_width), dtype=np.float32)
    return {
        'activity': torch.from_numpy(np.zeros((num_frames, num_classes), dtype=np.float32)),
        'energy': torch.from_numpy(z.copy()), 'peak': torch.from_numpy(z.copy()),
        'distance': torch.from_numpy(z.copy()), 'distance_mask': torch.from_numpy(z.copy()),
        'centroid': torch.from_numpy(np.zeros((num_frames, num_classes, 2), dtype=np.float32)),
        'centroid_mask': torch.from_numpy(np.zeros((num_frames, num_classes), dtype=np.float32)),
    }


def render_targets_from_sparse_cache(cache_path: Path, start_frame: int, num_frames: int, num_classes: int, map_height: int, map_width: int, distance_scale_cm: float = 500.0) -> dict[str, torch.Tensor]:
    obj = load_sparse_label_cache_raw(str(cache_path))
    out = _fix2_empty_targets(num_frames, num_classes, map_height, map_width)
    activity = out['activity'].numpy(); energy = out['energy'].numpy(); peak = out['peak'].numpy(); distance = out['distance'].numpy(); distance_mask = out['distance_mask'].numpy(); centroid = out['centroid'].numpy(); centroid_mask = out['centroid_mask'].numpy(); centroid_mass = np.zeros((num_frames, num_classes), dtype=np.float32)
    frames = obj['frames'].numpy(); idxs = np.where((frames >= start_frame) & (frames < start_frame + num_frames))[0]
    category_ids = obj['category_ids'].numpy(); distances = obj['distances'].numpy(); offsets = obj['offsets'].numpy(); points = obj['points'].float().numpy()
    sx = map_width / 360.0; sy = map_height / 180.0
    for i in idxs:
        lt = int(frames[i] - start_frame); c = int(category_ids[i])
        if c < 0 or c >= num_classes: continue
        pts = points[int(offsets[i]):int(offsets[i + 1])].astype(np.float32, copy=False)
        if pts.size == 0: continue
        activity[lt, c] = 1.0; _fix2_render_points_gaussian(energy[lt, c], pts, map_height, map_width); _fix2_add_centroid(centroid, centroid_mask, centroid_mass, lt, c, pts)
        xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1); ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1); vals = np.clip(pts[:, 2], 0.0, 1.0)
        best = int(np.argmax(vals)); peak[lt, c, ys[best], xs[best]] = 1.0
        dist = float(distances[i])
        if not np.isnan(dist):
            m = energy[lt, c] > 0.03; distance[lt, c][m] = dist / float(distance_scale_cm); distance_mask[lt, c][m] = 1.0
    return out


def render_targets(label_seq: LabelSequence, start_frame: int, num_frames: int, num_classes: int, map_height: int, map_width: int, distance_scale_cm: float = 500.0) -> dict[str, torch.Tensor]:
    out = _fix2_empty_targets(num_frames, num_classes, map_height, map_width)
    activity = out['activity'].numpy(); energy = out['energy'].numpy(); peak = out['peak'].numpy(); distance = out['distance'].numpy(); distance_mask = out['distance_mask'].numpy(); centroid = out['centroid'].numpy(); centroid_mask = out['centroid_mask'].numpy(); centroid_mass = np.zeros((num_frames, num_classes), dtype=np.float32)
    sx = map_width / 360.0; sy = map_height / 180.0
    for lt in range(num_frames):
        for inst in label_seq.instances_by_frame.get(start_frame + lt, []):
            c = int(inst.category_id)
            if c < 0 or c >= num_classes: continue
            pts = np.asarray(inst.points, dtype=np.float32)
            if pts.size == 0: continue
            activity[lt, c] = 1.0; _fix2_render_points_gaussian(energy[lt, c], pts, map_height, map_width); _fix2_add_centroid(centroid, centroid_mask, centroid_mass, lt, c, pts)
            xs = np.clip(np.floor(pts[:, 0] * sx).astype(np.int64), 0, map_width - 1); ys = np.clip(np.floor(pts[:, 1] * sy).astype(np.int64), 0, map_height - 1); vals = np.clip(pts[:, 2], 0.0, 1.0)
            best = int(np.argmax(vals)); peak[lt, c, ys[best], xs[best]] = 1.0
            if inst.distance is not None:
                m = energy[lt, c] > 0.03; distance[lt, c][m] = float(inst.distance) / float(distance_scale_cm); distance_mask[lt, c][m] = 1.0
    return out
'''
def patch_labels(s: str) -> str:
    return s if 'Fix-2 overrides: Gaussian-splatted targets' in s else s.rstrip() + labels_append
patch('av_seld/data/labels.py', patch_labels)

# 4) losses with centroid/circular loss and balanced peak loss
write('av_seld/models/losses.py', r'''
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits); dims = tuple(range(2, prob.ndim)); inter = (prob * target).sum(dim=dims); denom = prob.sum(dim=dims) + target.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def pearson_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-3) -> torch.Tensor:
    if mask is None: mask = target.amax(dim=(-1, -2), keepdim=True).gt(0).float()
    pred = pred * mask; target = target * mask
    if mask.sum() <= 0: return pred.sum() * 0.0
    pred = pred.flatten(2); target = target.flatten(2)
    pred = pred - pred.mean(dim=-1, keepdim=True); target = target - target.mean(dim=-1, keepdim=True)
    denom = (torch.sqrt(pred.square().sum(dim=-1) + eps) * torch.sqrt(target.square().sum(dim=-1) + eps)).clamp_min(eps)
    corr = (pred * target).sum(dim=-1) / denom; corr = torch.nan_to_num(corr).clamp(-1.0, 1.0)
    valid = (mask.flatten(2).amax(dim=-1) > 0) & (target.square().sum(dim=-1) > eps)
    return 1.0 - corr[valid].mean() if valid.any() else pred.sum() * 0.0


def balanced_peak_bce(logits: torch.Tensor, target: torch.Tensor, neg_weight: float = 0.05) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction='none'); pos = target.gt(0.5); neg = ~pos
    pos_loss = raw[pos].mean() if pos.any() else raw.sum() * 0.0
    if neg.any():
        with torch.no_grad():
            prob = torch.sigmoid(logits[neg]); k = max(1, int(0.02 * prob.numel())); idx = torch.topk(prob, k=min(k, prob.numel())).indices
        neg_loss = raw[neg][idx].mean()
    else:
        neg_loss = raw.sum() * 0.0
    return pos_loss + float(neg_weight) * neg_loss


def softargmax_centroid(prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    b, t, c, h, w = prob.shape; dev = prob.device; dtype = prob.dtype; p = prob.clamp_min(0.0); mass = p.sum(dim=(-1, -2)).clamp_min(eps)
    x01 = (torch.arange(w, device=dev, dtype=dtype) + 0.5) / float(w); th = x01 * (2.0 * torch.pi)
    s = (p * torch.sin(th).view(1,1,1,1,w)).sum(dim=(-1,-2)); co = (p * torch.cos(th).view(1,1,1,1,w)).sum(dim=(-1,-2))
    ang = torch.atan2(s, co); ang = torch.where(ang < 0, ang + 2.0 * torch.pi, ang); px = ang / (2.0 * torch.pi)
    y01 = (torch.arange(h, device=dev, dtype=dtype) + 0.5) / float(h); py = (p * y01.view(1,1,1,h,1)).sum(dim=(-1,-2)) / mass
    return torch.stack([px, py], dim=-1)


def circular_centroid_loss(prob: torch.Tensor, target_centroid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    pred = softargmax_centroid(prob); target = target_centroid.to(pred.device, pred.dtype); mask = mask.to(pred.device, pred.dtype)
    dx = torch.abs(pred[..., 0] - target[..., 0]); dx = torch.minimum(dx, 1.0 - dx); dy = torch.abs(pred[..., 1] - target[..., 1])
    return ((dx + dy) * mask).sum() / mask.sum().clamp_min(1.0)


class SAILoss(nn.Module):
    def __init__(self, cfg: dict, pos_weight: torch.Tensor | None = None):
        super().__init__(); self.weights = cfg.get('loss', {}); self.register_buffer('pos_weight', pos_weight if pos_weight is not None else torch.ones(int(cfg.get('num_classes', 13))))

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        dev = outputs['activity_logits'].device; act_t = batch['activity'].to(dev); energy_t = batch['energy'].to(dev); peak_t = batch['peak'].to(dev); dist_t = batch['distance'].to(dev); dist_mask = batch['distance_mask'].to(dev)
        activity = F.binary_cross_entropy_with_logits(outputs['activity_logits'], act_t, pos_weight=self.pos_weight.to(dev))
        active_map = energy_t.amax(dim=(-1, -2), keepdim=True).gt(0).float(); pos_w = float(self.weights.get('energy_positive_weight', 18.0)); neg_w = float(self.weights.get('energy_active_negative_weight', 0.08)); silent_w = float(self.weights.get('energy_silent_weight', 0.01))
        ew = torch.where(energy_t > 0, torch.full_like(energy_t, pos_w), torch.full_like(energy_t, neg_w)); ew = torch.where(active_map > 0, ew, torch.full_like(ew, silent_w))
        energy_bce = (F.binary_cross_entropy_with_logits(outputs['energy_logits'], energy_t, reduction='none') * ew).sum() / ew.sum().clamp_min(1.0)
        energy_prob = torch.sigmoid(outputs['energy_logits']); energy_l1 = F.smooth_l1_loss(energy_prob * active_map, energy_t * active_map) if active_map.sum() > 0 else F.smooth_l1_loss(energy_prob, energy_t)
        dice = soft_dice_loss(outputs['energy_logits'], energy_t); pearson_w = float(self.weights.get('pearson', 0.0)); pearson = pearson_loss(energy_prob, energy_t, active_map) if pearson_w > 0 else energy_t.sum() * 0.0
        peak = balanced_peak_bce(outputs['peak_logits'], peak_t, neg_weight=float(self.weights.get('peak_neg_weight', 0.05)))
        pred_dist = F.softplus(outputs['distance_raw']); distance = F.smooth_l1_loss(pred_dist[dist_mask > 0], dist_t[dist_mask > 0]) if dist_mask.sum() > 0 else pred_dist.sum() * 0.0
        centroid = circular_centroid_loss(energy_prob, batch['centroid'], batch['centroid_mask']) if 'centroid' in batch else energy_prob.sum() * 0.0
        smoothness = (energy_prob[:, 1:] - energy_prob[:, :-1]).abs().mean() if energy_prob.shape[1] > 1 else energy_prob.sum() * 0.0
        loss = float(self.weights.get('activity', 0.5))*activity + float(self.weights.get('energy', 6.0))*(energy_bce+energy_l1) + float(self.weights.get('dice', 1.5))*dice + pearson_w*pearson + float(self.weights.get('peak', 2.0))*peak + float(self.weights.get('distance', 0.3))*distance + float(self.weights.get('centroid', 3.0))*centroid + float(self.weights.get('smoothness', 0.02))*smoothness
        loss = torch.nan_to_num(loss, nan=1e4, posinf=1e4, neginf=1e4)
        metrics = {'loss': float(loss.detach().cpu()), 'activity': float(activity.detach().cpu()), 'energy': float((energy_bce+energy_l1).detach().cpu()), 'dice': float(dice.detach().cpu()), 'pearson': float(pearson.detach().cpu()), 'peak': float(peak.detach().cpu()), 'distance': float(distance.detach().cpu()), 'centroid': float(centroid.detach().cpu()), 'smoothness': float(smoothness.detach().cpu())}
        return loss, metrics
''')

# 5) collate/train include centroid keys and metric column
def patch_collate(s: str) -> str:
    return s if '"centroid",' in s else s.replace('        "distance_mask",\n', '        "distance_mask",\n        "centroid",\n        "centroid_mask",\n')
patch('av_seld/data/collate.py', patch_collate)

def patch_train(s: str) -> str:
    if '"centroid",' not in s.split('def move_batch', 1)[1].split(']:', 1)[0]:
        s = s.replace('        "distance_mask",\n', '        "distance_mask",\n        "centroid",\n        "centroid_mask",\n', 1)
    if '        "centroid",\n        "smoothness",' not in s:
        s = s.replace('        "distance",\n        "smoothness",', '        "distance",\n        "centroid",\n        "smoothness",')
    if '"centroid": val_metrics.get("val_centroid", 0.0),' not in s:
        s = s.replace('                    "distance": val_metrics.get("val_distance", 0.0),\n                    "smoothness": val_metrics.get("val_smoothness", 0.0),', '                    "distance": val_metrics.get("val_distance", 0.0),\n                    "centroid": val_metrics.get("val_centroid", 0.0),\n                    "smoothness": val_metrics.get("val_smoothness", 0.0),')
    return s
patch('av_seld/train.py', patch_train)

# 6) loss profile and configs
def patch_profiles(s: str) -> str:
    if 'fix2_coord_centroid:' in s: return s
    return s.rstrip() + '''\n\n  fix2_coord_centroid:\n    activity: 0.5\n    energy: 6.0\n    dice: 1.5\n    peak: 2.0\n    distance: 0.3\n    centroid: 3.0\n    pearson: 1.0\n    smoothness: 0.02\n    energy_positive_weight: 18.0\n    energy_active_negative_weight: 0.08\n    energy_silent_weight: 0.01\n    peak_neg_weight: 0.05\n'''
patch('configs/loss_profiles.yaml', patch_profiles)

write('configs/av_heatmap_cached_aug_fix2.yaml', '''
_base_: av_heatmap_cached_aug.yaml
run_name: full_heatmap_cached_fix2_coord_centroid
loss_profile: fix2_coord_centroid

data:
  visual_cache_root: /home/wanghuayang/code/av_seld/data/visual_cache_embedding_fix2
  label_cache_root: /home/wanghuayang/code/av_seld/data/label_cache_sparse
  require_label_cache: true
  use_audio_cache: true
  use_visual_cache: true
  require_video: true
  require_visual_cache: true
  chunk_frames: 96
  train_random_crop: true

visual:
  enabled: true
  visual_mode: heatmap_embedding
  heatmap_embedding_dim: 192
  use_heatmap_encoder: false
  use_heatmap_embedding: true
  use_structured_tokens: false
  use_object_tokens: false
  use_pose_tokens: false

model:
  d_model: 192
  conformer_layers: 4
  decoder_layers: 2
  visual_layers: 1
  heads: 6
  dropout: 0.15
  map_height: 45
  map_width: 90
  map_rank: 32

train:
  epochs: 30
  batch_size: 2
  lr: 0.0001
  amp: false
  log_every: 10

postprocess:
  export_mode: contour_region_points
  activity_threshold: 0.25
  energy_threshold: 0.20
  peak_threshold: 0.20
  relative_threshold: 0.40
  min_instance_score: 0.30
''')

write('configs/debug_overfit_fix2.yaml', '''
_base_: av_heatmap_cached_aug_fix2.yaml
run_name: debug_overfit_fix2_coord_centroid

augment:
  enabled: false

train:
  epochs: 40
  batch_size: 1
  lr: 0.0002
  max_train_steps: null
  log_every: 1
''')

# 7) inspection script
write('av_seld/scripts/inspect_fix2_batch.py', r'''
from __future__ import annotations
import argparse
import torch
from av_seld.data.dataset import SAISELDSequenceDataset
from av_seld.models import build_model
from av_seld.utils.config import load_config


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--split', default='train'); p.add_argument('--index', type=int, default=0); p.add_argument('--checkpoint', default=None); args = p.parse_args()
    cfg = load_config(args.config); ds = SAISELDSequenceDataset(cfg, args.split, training=False); item = ds[args.index]
    print('sequence:', item['split_dir'], item['sequence'], 'start:', item['start_frame'])
    print('audio:', tuple(item['audio'].shape), 'std:', float(item['audio'].std()))
    print('visual:', tuple(item['visual'].shape), 'mask_valid:', int(item['visual_mask'].sum()))
    print('heatmap_embedding:', tuple(item['heatmap_embedding'].shape), 'std:', float(item['heatmap_embedding'].std()))
    if item['heatmap_embedding'].shape[-1] >= 192:
        coord = item['heatmap_embedding'].reshape(item['heatmap_embedding'].shape[0], -1, 8)[..., 4:8]
        print('visual coord stats mean/std:', float(coord.mean()), float(coord.std()))
    print('energy:', tuple(item['energy'].shape), 'max:', float(item['energy'].max()), 'positive>0.03:', int((item['energy'] > 0.03).sum()))
    print('peak positives:', int((item['peak'] > 0.5).sum()))
    print('activity classes:', torch.where(item['activity'].sum(dim=0) > 0)[0].tolist())
    print('centroid:', tuple(item['centroid'].shape), 'mask_count:', int(item['centroid_mask'].sum()))
    if item['centroid_mask'].sum() > 0:
        cm = item['centroid'][item['centroid_mask'] > 0]
        print('centroid x std/y std:', float(cm[:, 0].std()), float(cm[:, 1].std()))
    model = build_model(cfg).eval()
    if args.checkpoint:
        obj = torch.load(args.checkpoint, map_location='cpu'); sd = obj.get('model', obj.get('state_dict', obj)); model.load_state_dict(sd, strict=False)
    with torch.no_grad():
        out = model(item['audio'].unsqueeze(0), item['visual'].unsqueeze(0), item['visual_mask'].unsqueeze(0), item['visual_tokens'].unsqueeze(0), item['visual_token_mask'].unsqueeze(0), item['heatmap_embedding'].unsqueeze(0))
    e = torch.sigmoid(out['energy_logits'])[0]; t, c, h, w = e.shape; flat = e.flatten(2); top_class = flat.max(dim=-1).values.mean(dim=0).argmax().item(); arg = flat[:, top_class].argmax(dim=-1); ys = (arg // w).float(); xs = (arg % w).float()
    print('raw top_class:', top_class); print('raw argmax unique:', int(torch.unique(arg).numel()), 'x_std:', float(xs.std()), 'y_std:', float(ys.std()))

if __name__ == '__main__': main()
''')
print('\nFix-2 patch applied. Rebuild visual_cache_embedding_fix2 before training.')
