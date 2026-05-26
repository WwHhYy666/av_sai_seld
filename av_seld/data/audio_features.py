from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


MIC_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def load_audio_segment(path: Path, start_frame: int, num_frames: int, sample_rate: int = 24000, fps: int = 10) -> torch.Tensor:
    """Load a 4-channel waveform segment aligned to 10 FPS frame tokens."""
    start_sample = int(start_frame / fps * sample_rate)
    num_samples = int(num_frames / fps * sample_rate)
    stop_sample = start_sample + num_samples
    data, sr = sf.read(path, start=start_sample, stop=stop_sample, always_2d=True, dtype="float32")
    if sr != sample_rate:
        raise ValueError(f"{path} has sample rate {sr}, expected {sample_rate}")
    if data.shape[0] < num_samples:
        pad = np.zeros((num_samples - data.shape[0], data.shape[1]), dtype=np.float32)
        data = np.concatenate([data, pad], axis=0)
    if data.shape[1] < 4:
        data = np.pad(data, ((0, 0), (0, 4 - data.shape[1])), mode="constant")
    return torch.from_numpy(data[:, :4].T.copy())


def _resample_freq(x: torch.Tensor, n_mels: int) -> torch.Tensor:
    # x: [C, F, N]
    x = x.unsqueeze(0)
    x = F.interpolate(x, size=(n_mels, x.shape[-1]), mode="bilinear", align_corners=False)
    return x.squeeze(0)


def _aggregate_to_fps(x: torch.Tensor, num_frames: int, reduce: str = "mean") -> torch.Tensor:
    # x: [..., fine_frames]
    fine = x.shape[-1]
    per = max(1, int(math.ceil(fine / num_frames)))
    pad = per * num_frames - fine
    if pad > 0:
        x = F.pad(x, (0, pad))
    x = x.reshape(*x.shape[:-1], num_frames, per)
    if reduce == "max":
        return x.max(dim=-1).values
    return x.mean(dim=-1)


def waveform_to_features(
    waveform: torch.Tensor,
    sample_rate: int = 24000,
    n_fft: int = 512,
    hop_length: int = 240,
    win_length: int = 512,
    n_mels: int = 64,
    gcc_max_lag: int = 8,
    target_frames: int | None = None,
) -> torch.Tensor:
    """Extract log-magnitude, IPD, and compact GCC-PHAT features at 10 FPS.

    Returns:
        Tensor with shape [T, n_mels, 22] for four microphone channels.
    """
    if waveform.ndim != 2:
        raise ValueError(f"Expected [C, samples] waveform, got {tuple(waveform.shape)}")
    waveform = waveform.float()
    channels, samples = waveform.shape
    if channels < 4:
        waveform = F.pad(waveform, (0, 0, 0, 4 - channels))
    target_frames = target_frames or max(1, round(samples / sample_rate * 10))
    window = torch.hann_window(win_length, device=waveform.device)
    stft = torch.stft(
        waveform[:4],
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.log1p(stft.abs())
    mag = _resample_freq(mag, n_mels)
    mag = _aggregate_to_fps(mag, target_frames).permute(2, 1, 0)  # [T,F,4]

    phase = torch.angle(stft)
    ipd_parts: list[torch.Tensor] = []
    for a, b in MIC_PAIRS:
        diff = phase[a] - phase[b]
        ipd_parts.append(torch.cos(diff))
        ipd_parts.append(torch.sin(diff))
    ipd = torch.stack(ipd_parts, dim=0)  # [12,F,N]
    ipd = _resample_freq(ipd, n_mels)
    ipd = _aggregate_to_fps(ipd, target_frames).permute(2, 1, 0)  # [T,F,12]

    gcc_values: list[torch.Tensor] = []
    for a, b in MIC_PAIRS:
        cross = stft[a] * stft[b].conj()
        phat = cross / cross.abs().clamp_min(1e-6)
        corr = torch.fft.irfft(phat, n=n_fft, dim=0)
        lags = torch.cat([corr[-gcc_max_lag:], corr[: gcc_max_lag + 1]], dim=0)
        gcc_values.append(lags.abs().max(dim=0).values)
    gcc = torch.stack(gcc_values, dim=0)  # [6, fine]
    gcc = _aggregate_to_fps(gcc, target_frames).permute(1, 0)  # [T,6]
    gcc = gcc[:, None, :].expand(-1, n_mels, -1)

    feat = torch.cat([mag, ipd, gcc], dim=-1)
    feat = torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.contiguous()


def extract_features_for_segment(audio_path: Path, start_frame: int, num_frames: int, cfg: dict) -> torch.Tensor:
    audio_cfg = cfg.get("audio", {})
    sample_rate = int(cfg.get("sample_rate", 24000))
    fps = int(cfg.get("fps", 10))
    waveform = load_audio_segment(audio_path, start_frame, num_frames, sample_rate=sample_rate, fps=fps)
    return waveform_to_features(
        waveform,
        sample_rate=sample_rate,
        n_fft=int(audio_cfg.get("n_fft", 512)),
        hop_length=int(audio_cfg.get("hop_length", 240)),
        win_length=int(audio_cfg.get("win_length", 512)),
        n_mels=int(audio_cfg.get("n_mels", 64)),
        gcc_max_lag=int(audio_cfg.get("gcc_max_lag", 8)),
        target_frames=num_frames,
    )


def load_audio_cache_segment(cache_root: Path, split_dir: str, sequence: str, start_frame: int, num_frames: int) -> torch.Tensor | None:
    path = cache_root / split_dir / f"{sequence}.pt"
    if not path.exists():
        return None
    obj = torch.load(path, map_location="cpu")
    feat = obj["features"].float() if isinstance(obj, dict) and "features" in obj else obj.float()
    chunk = feat[start_frame : start_frame + num_frames]
    if chunk.shape[0] < num_frames:
        pad = torch.zeros(num_frames - chunk.shape[0], *feat.shape[1:], dtype=feat.dtype)
        chunk = torch.cat([chunk, pad], dim=0)
    return chunk.contiguous()


def wav_duration_seconds(path: Path) -> float:
    info = sf.info(path)
    return float(info.frames) / float(info.samplerate)
