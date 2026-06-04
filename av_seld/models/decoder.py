from __future__ import annotations

import torch
from torch import nn


def make_2d_coords(height: int, width: int) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, height)
    x01 = (torch.arange(width, dtype=torch.float32) + 0.5) / float(width)
    yy, xx = torch.meshgrid(y, x01, indexing='ij')
    sinx = torch.sin(xx * 2.0 * torch.pi)
    cosx = torch.cos(xx * 2.0 * torch.pi)
    return torch.stack([sinx, cosx, yy, yy.square()], dim=-1).reshape(height * width, 4)


class CoordinateBasisMapHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_classes: int,
        map_height: int,
        map_width: int,
        rank: int = 32,
        dropout: float = 0.1,
        logit_bias: float = 0.0,
    ):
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
        self.class_bias = nn.Parameter(torch.full((self.num_classes,), float(logit_bias)))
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


class CoordinateGaussianMapHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_classes: int,
        map_height: int,
        map_width: int,
        dropout: float = 0.1,
        map_rank: int = 32,
        sigma_x: float = 0.025,
        sigma_y: float = 0.055,
        logit_bias: float = -3.5,
        residual_scale: float = 0.10,
        prior_blend: float = 0.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.map_height = int(map_height)
        self.map_width = int(map_width)
        self.sigma_x = float(sigma_x)
        self.sigma_y = float(sigma_y)
        self.residual_scale = float(residual_scale)
        self.prior_blend = float(prior_blend)
        self.coord = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.num_classes * 2),
        )
        self.amplitude = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.num_classes),
        )
        self.residual = CoordinateBasisMapHead(
            d_model,
            self.num_classes,
            self.map_height,
            self.map_width,
            rank=map_rank,
            dropout=dropout,
        )
        x = (torch.arange(self.map_width, dtype=torch.float32) + 0.5) / float(self.map_width)
        y = (torch.arange(self.map_height, dtype=torch.float32) + 0.5) / float(self.map_height)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        self.register_buffer("grid_x", xx.view(1, 1, 1, self.map_height, self.map_width), persistent=False)
        self.register_buffer("grid_y", yy.view(1, 1, 1, self.map_height, self.map_width), persistent=False)
        last_coord = self.coord[-1]
        if isinstance(last_coord, nn.Linear):
            nn.init.normal_(last_coord.weight, mean=0.0, std=0.01)
            nn.init.zeros_(last_coord.bias)
        last_amp = self.amplitude[-1]
        if isinstance(last_amp, nn.Linear):
            nn.init.normal_(last_amp.weight, mean=0.0, std=0.01)
            nn.init.constant_(last_amp.bias, float(logit_bias))

    def forward(self, tokens: torch.Tensor, coord_prior_xy: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = tokens.shape
        xy = torch.sigmoid(self.coord(tokens).view(b, t, self.num_classes, 2))
        if coord_prior_xy is not None and self.prior_blend > 0:
            prior = coord_prior_xy.to(device=tokens.device, dtype=tokens.dtype).clamp(0.0, 1.0).unsqueeze(2)
            blend = float(min(max(self.prior_blend, 0.0), 1.0))
            pred_theta = xy[..., 0] * (2.0 * torch.pi)
            prior_theta = prior[..., 0] * (2.0 * torch.pi)
            sin_x = (1.0 - blend) * torch.sin(pred_theta) + blend * torch.sin(prior_theta)
            cos_x = (1.0 - blend) * torch.cos(pred_theta) + blend * torch.cos(prior_theta)
            theta = torch.atan2(sin_x, cos_x)
            theta = torch.where(theta < 0, theta + 2.0 * torch.pi, theta)
            x = theta / (2.0 * torch.pi)
            y = ((1.0 - blend) * xy[..., 1] + blend * prior[..., 1]).clamp(0.0, 1.0)
            xy = torch.stack([x, y], dim=-1)
        amp = self.amplitude(tokens).view(b, t, self.num_classes, 1, 1)
        cx = xy[..., 0].view(b, t, self.num_classes, 1, 1)
        cy = xy[..., 1].view(b, t, self.num_classes, 1, 1)
        dx = torch.abs(self.grid_x.to(tokens.device, tokens.dtype) - cx)
        dx = torch.minimum(dx, 1.0 - dx)
        dy = self.grid_y.to(tokens.device, tokens.dtype) - cy
        shape = -0.5 * (
            (dx / max(1e-4, self.sigma_x)).square()
            + (dy / max(1e-4, self.sigma_y)).square()
        )
        logits = amp + shape
        if self.residual_scale:
            logits = logits + float(self.residual_scale) * self.residual(tokens)
        return logits, xy


class DenseSAIDecoder(nn.Module):
    def __init__(self, d_model: int, num_classes: int, map_height: int, map_width: int, dropout: float = 0.1, map_rank: int = 32, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        map_head = str(cfg.get("map_head", "basis")).lower()
        self.activity = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))
        self.use_coord_gaussian = map_head in {"coord_gaussian", "coordinate_gaussian", "gaussian_coord"}
        if self.use_coord_gaussian:
            self.energy = CoordinateGaussianMapHead(
                d_model,
                num_classes,
                map_height,
                map_width,
                map_rank=map_rank,
                dropout=dropout,
                sigma_x=float(cfg.get("coord_gaussian_sigma_x", 0.025)),
                sigma_y=float(cfg.get("coord_gaussian_sigma_y", 0.055)),
                logit_bias=float(cfg.get("energy_logit_bias", -3.5)),
                residual_scale=float(cfg.get("coord_residual_scale", 0.10)),
                prior_blend=float(cfg.get("coord_prior_blend", 0.0)),
            )
            self.peak = CoordinateGaussianMapHead(
                d_model,
                num_classes,
                map_height,
                map_width,
                map_rank=map_rank,
                dropout=dropout,
                sigma_x=float(cfg.get("peak_gaussian_sigma_x", 0.018)),
                sigma_y=float(cfg.get("peak_gaussian_sigma_y", 0.040)),
                logit_bias=float(cfg.get("peak_logit_bias", -4.0)),
                residual_scale=float(cfg.get("coord_residual_scale", 0.10)),
                prior_blend=float(cfg.get("coord_prior_blend", 0.0)),
            )
        else:
            self.energy = CoordinateBasisMapHead(
                d_model,
                num_classes,
                map_height,
                map_width,
                rank=map_rank,
                dropout=dropout,
                logit_bias=float(cfg.get("energy_logit_bias", -3.5)),
            )
            self.peak = CoordinateBasisMapHead(
                d_model,
                num_classes,
                map_height,
                map_width,
                rank=map_rank,
                dropout=dropout,
                logit_bias=float(cfg.get("peak_logit_bias", -4.0)),
            )
        self.distance = CoordinateBasisMapHead(d_model, num_classes, map_height, map_width, rank=map_rank, dropout=dropout)

    @torch.no_grad()
    def set_activity_prior(self, positive_rate: torch.Tensor) -> None:
        rate = positive_rate.to(device=self.activity[-1].bias.device, dtype=self.activity[-1].bias.dtype).clamp(1e-4, 1.0 - 1e-4)
        self.activity[-1].bias.copy_(torch.logit(rate))

    def forward(self, tokens: torch.Tensor, coord_prior_xy: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        activity = self.activity(tokens)
        if self.use_coord_gaussian:
            energy, coord_xy = self.energy(tokens, coord_prior_xy=coord_prior_xy)
            peak, peak_coord_xy = self.peak(tokens, coord_prior_xy=coord_prior_xy)
            return {
                'activity_logits': activity,
                'energy_logits': energy,
                'peak_logits': peak,
                'distance_raw': self.distance(tokens),
                'coord_xy': coord_xy,
                'peak_coord_xy': peak_coord_xy,
            }
        return {
            'activity_logits': activity,
            'energy_logits': self.energy(tokens),
            'peak_logits': self.peak(tokens),
            'distance_raw': self.distance(tokens),
        }
