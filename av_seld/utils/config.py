from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import yaml


def _deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key == "_base_":
            continue
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_update(dict(out[key]), value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config with a simple `_base_` inheritance key."""
    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_name = cfg.get("_base_")
    if base_name:
        base_path = (cfg_path.parent / base_name).resolve()
        base_cfg = load_config(base_path)
        cfg = _deep_update(base_cfg, cfg)
    cfg["config_path"] = str(cfg_path)
    resolved = resolve_config(cfg)
    profile = resolved.get("loss_profile")
    if profile:
        resolved = apply_loss_profile(resolved, str(profile))
    return resolved


def load_loss_profiles(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load optional loss profiles from configs/loss_profiles.yaml."""
    candidates: list[Path] = []
    if config_path is not None:
        cfg_path = Path(config_path)
        candidates.append(cfg_path.parent / "loss_profiles.yaml")
    candidates.append(Path("configs/loss_profiles.yaml"))
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            return data.get("profiles", data)
    return {}


def apply_loss_profile(cfg: dict[str, Any], profile_name: str) -> dict[str, Any]:
    """Overlay a named loss profile onto cfg['loss']."""
    out = copy.deepcopy(cfg)
    profiles = dict(out.get("loss_profiles", {}) or {})
    profiles.update(load_loss_profiles(out.get("config_path")))
    if profile_name not in profiles:
        raise KeyError(f"Unknown loss_profile `{profile_name}`. Available: {sorted(profiles)}")
    out["loss_profile"] = profile_name
    out["loss"] = _deep_update(dict(out.get("loss", {}) or {}), dict(profiles[profile_name] or {}))
    return out


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides in dotted form: key.sub=value."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item}")
        key, value = item.split("=", 1)
        cur: Any
        lower = value.lower()
        if lower in {"true", "false"}:
            cur = lower == "true"
        elif lower in {"none", "null"}:
            cur = None
        else:
            try:
                cur = int(value)
            except ValueError:
                try:
                    cur = float(value)
                except ValueError:
                    cur = value
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = cur
    return out


def resolve_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize path-like config entries and mirror map sizes into model/data."""
    out = copy.deepcopy(cfg)
    for key in (
        "project_root",
        "audio_root",
        "video_root",
        "labels_root",
        "frames_root",
        "audio_cache_root",
        "stats_root",
        "experiments_root",
        "outputs_root",
    ):
        if out.get(key) is not None:
            out[key] = str(Path(out[key]).expanduser())
    data = out.setdefault("data", {})
    model = out.setdefault("model", {})
    if "map_height" in data:
        model["map_height"] = int(model.get("map_height", data["map_height"]))
    if "map_width" in data:
        model["map_width"] = int(model.get("map_width", data["map_width"]))
    model["audio_in_channels"] = int(model.get("audio_in_channels", out.get("audio", {}).get("in_channels", 22)))
    return out


def save_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, sort_keys=False, allow_unicode=False)


def get_path(cfg: Mapping[str, Any], key: str) -> Path:
    value = cfg.get(key)
    if value is None:
        raise KeyError(f"Config path `{key}` is not set")
    return Path(str(value)).expanduser()
