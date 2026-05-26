from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from av_seld.data.dataset import discover_sequences, scan_sequence_inventory
from av_seld.data.labels import render_targets_from_sparse_cache, sparse_label_cache_path
from av_seld.data.video_features import load_visual_cache_segment
from av_seld.utils.config import load_config


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_summary(path: Path) -> dict[str, Any] | None:
    data = _read_json(path)
    if data is None:
        return None
    keys = [
        "root",
        "output_root",
        "source_root",
        "source_cache",
        "config",
        "cache_type",
        "split",
        "num_sequences",
        "num_built",
        "num_skipped",
        "num_missing_source",
        "num_failed",
        "max_points_per_instance",
    ]
    out = {key: data[key] for key in keys if key in data}
    out["num_files_listed"] = len(data.get("files", [])) if isinstance(data.get("files"), list) else None
    out["num_excluded_missing_video_sequences"] = len(data.get("excluded_missing_video_sequences", []))
    return out


def _tensor_stats(x: torch.Tensor, max_elements: int = 500_000) -> dict[str, Any]:
    x = x.detach().cpu()
    sampled = False
    if x.numel() > max_elements:
        flat = x.reshape(-1)
        step = max(1, flat.numel() // max_elements)
        x_check = flat[::step][:max_elements]
        sampled = True
    else:
        x_check = x
    finite = torch.isfinite(x_check)
    stats: dict[str, Any] = {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "finite": bool(finite.all().item()),
        "finite_sampled": sampled,
        "finite_checked_elements": int(x_check.numel()),
        "num_nan": None if sampled else int(torch.isnan(x).sum().item()) if x.is_floating_point() else 0,
        "num_inf": None if sampled else int(torch.isinf(x).sum().item()) if x.is_floating_point() else 0,
    }
    if x.numel() and x.is_floating_point():
        xf = x_check[finite]
        if xf.numel():
            stats["min"] = float(xf.min().item())
            stats["max"] = float(xf.max().item())
            stats["mean"] = float(xf.mean().item())
    return stats


def _load_audio_features(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "features" in obj:
        return obj["features"].float()
    if isinstance(obj, torch.Tensor):
        return obj.float()
    raise TypeError(f"Unsupported audio cache object in {path}: {type(obj)!r}")


def _label_stats(cache_path: Path) -> dict[str, Any]:
    obj = torch.load(cache_path, map_location="cpu")
    frames = obj.get("frames")
    points = obj.get("points")
    out: dict[str, Any] = {"min_frame": None, "max_frame": None, "num_instances": 0, "points": None}
    if frames is None or frames.numel() == 0:
        return out
    out["min_frame"] = int(frames.min().item())
    out["max_frame"] = int(frames.max().item())
    out["num_instances"] = int(frames.numel())
    if points is not None:
        out["points"] = _tensor_stats(points.float(), max_elements=500_000)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_report_samples", type=int, default=5)
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["project_root"]).expanduser()
    data_cfg = cfg.get("data", {})
    audio_root = Path(data_cfg.get("audio_cache_root", cfg.get("audio_cache_root", ""))).expanduser()
    visual_root = Path(data_cfg.get("visual_cache_root", cfg.get("visual_cache_root", ""))).expanduser()
    label_root = Path(data_cfg.get("label_cache_root", "")).expanduser() if data_cfg.get("label_cache_root") else None
    fps = int(cfg.get("fps", 10))
    chunk_frames = int(data_cfg.get("chunk_frames", 96))
    map_height = int(data_cfg.get("map_height", cfg.get("model", {}).get("map_height", 45)))
    map_width = int(data_cfg.get("map_width", cfg.get("model", {}).get("map_width", 90)))
    num_classes = int(cfg.get("num_classes", 13))
    max_points = int(data_cfg.get("max_label_points_per_instance", 96))
    expected_audio_channels = int(cfg.get("model", {}).get("audio_in_channels", 22))
    expected_mels = int(cfg.get("audio", {}).get("n_mels", 64))
    expected_embedding_dim = int(cfg.get("visual", {}).get("heatmap_embedding_dim", 96))

    inventory = scan_sequence_inventory(cfg)
    all_records = []
    excluded: dict[str, int] = {}
    for split in ("train", "test"):
        records, skipped = discover_sequences(cfg, split, return_excluded=True)
        all_records.extend(records)
        excluded[split] = len(skipped)

    report: dict[str, Any] = {
        "config": str(Path(args.config).resolve()),
        "audio_cache_root": str(audio_root),
        "visual_cache_root": str(visual_root),
        "label_cache_root": str(label_root) if label_root else None,
        "audio_manifest": _manifest_summary(audio_root / "manifest.json"),
        "visual_manifest": _manifest_summary(visual_root / "manifest.json"),
        "label_manifest": _manifest_summary(label_root / "manifest.json") if label_root else None,
        "inventory": inventory,
        "effective_sequences": len(all_records),
        "effective_split_counts": {
            "train": len(discover_sequences(cfg, "train")),
            "test": len(discover_sequences(cfg, "test")),
        },
        "excluded_split_counts": excluded,
        "checks": {
            "require_video": bool(data_cfg.get("require_video", False)),
            "require_visual_cache": bool(data_cfg.get("require_visual_cache", False)),
            "use_audio_cache": bool(data_cfg.get("use_audio_cache", cfg.get("audio", {}).get("use_cache", False))),
            "use_visual_cache": bool(data_cfg.get("use_visual_cache", False)),
            "fps": fps,
            "audio_expected_shape_tail": [expected_mels, expected_audio_channels],
            "visual_expected_embedding_dim": expected_embedding_dim,
            "label_expected_dense_shape": [chunk_frames, num_classes, map_height, map_width],
        },
        "summary": {
            "missing_audio_cache": 0,
            "missing_visual_cache": 0,
            "missing_label_cache": 0,
            "shape_failures": 0,
            "non_finite_failures": 0,
            "alignment_warnings": 0,
        },
        "samples": [],
        "failures": [],
        "warnings": [],
    }

    seen: set[str] = set()
    for record in all_records:
        key = f"{record.split_dir}/{record.sequence}"
        if key in seen:
            continue
        seen.add(key)
        expected_frames = int(round(record.duration_sec * fps))
        audio_path = audio_root / record.split_dir / f"{record.sequence}.pt"
        visual_path = record.visual_cache_path
        label_path = sparse_label_cache_path(label_root, record.split_dir, record.sequence, max_points) if label_root else None
        include_dense_sample = len(report["samples"]) < args.max_report_samples
        item: dict[str, Any] = {
            "sequence": key,
            "expected_frames_from_audio_duration": expected_frames,
            "max_label_frame_plus_one": record.max_label_frame + 1,
            "audio_cache": str(audio_path),
            "visual_cache": str(visual_path) if visual_path else None,
            "label_cache": str(label_path) if label_path else None,
        }

        def fail(kind: str, message: str) -> None:
            report["failures"].append({"sequence": key, "kind": kind, "message": message})

        def warn(kind: str, message: str) -> None:
            report["warnings"].append({"sequence": key, "kind": kind, "message": message})

        if not audio_path.exists():
            report["summary"]["missing_audio_cache"] += 1
            fail("missing_audio_cache", str(audio_path))
        else:
            audio = _load_audio_features(audio_path)
            item["audio"] = _tensor_stats(audio)
            audio_t = int(audio.shape[0]) if audio.ndim else 0
            if audio.ndim != 3 or list(audio.shape[1:]) != [expected_mels, expected_audio_channels]:
                report["summary"]["shape_failures"] += 1
                fail("audio_shape", f"got {list(audio.shape)}, expected [T,{expected_mels},{expected_audio_channels}]")
            if not item["audio"]["finite"]:
                report["summary"]["non_finite_failures"] += 1
                fail("audio_non_finite", str(audio_path))
            if abs(audio_t - expected_frames) > 1:
                report["summary"]["alignment_warnings"] += 1
                fail("audio_time_alignment", f"audio_T={audio_t}, expected={expected_frames}")

        if visual_path is None or not visual_path.exists():
            report["summary"]["missing_visual_cache"] += 1
            fail("missing_visual_cache", str(visual_path))
        else:
            visual_pack = load_visual_cache_segment(
                visual_path,
                start_frame=0,
                num_frames=min(chunk_frames, max(1, expected_frames)),
                expected_channels=int(cfg.get("visual", {}).get("heatmap_channels", 24)),
                visual_cfg=cfg.get("visual", {}),
            )
            embedding = visual_pack["heatmap_embedding"]
            item["visual_embedding"] = _tensor_stats(embedding)
            item["visual_mask_valid_frames_in_first_chunk"] = int(visual_pack["visual_mask"].sum().item())
            if embedding.ndim != 2 or embedding.shape[-1] != expected_embedding_dim:
                report["summary"]["shape_failures"] += 1
                fail("visual_embedding_shape", f"got {list(embedding.shape)}, expected [T,{expected_embedding_dim}]")
            if not torch.isfinite(embedding).all().item():
                report["summary"]["non_finite_failures"] += 1
                fail("visual_embedding_non_finite", str(visual_path))

        if label_path is None or not label_path.exists():
            report["summary"]["missing_label_cache"] += 1
            fail("missing_label_cache", str(label_path))
        else:
            raw_label = _label_stats(label_path)
            item["label_cache_frames"] = raw_label
            points_stats = raw_label.get("points")
            if points_stats is not None and not points_stats.get("finite", True):
                report["summary"]["non_finite_failures"] += 1
                fail("label_points_non_finite", str(label_path))
            min_frame = raw_label.get("min_frame")
            max_frame = raw_label.get("max_frame")
            if max_frame is not None and max_frame + 1 > expected_frames + math.ceil(fps):
                report["summary"]["alignment_warnings"] += 1
                warn(
                    "label_extends_beyond_audio",
                    f"max_label_frame={max_frame}, expected_audio_frames={expected_frames}; "
                    "with data.scan_label_max_frame=true, dataset/inference cover the label/visual span "
                    "and pad missing audio-cache tail frames with zeros",
                )
            if include_dense_sample:
                targets = render_targets_from_sparse_cache(
                    label_path,
                    start_frame=0,
                    num_frames=chunk_frames,
                    num_classes=num_classes,
                    map_height=map_height,
                    map_width=map_width,
                    distance_scale_cm=float(cfg.get("model", {}).get("distance_scale_cm", 500.0)),
                )
                dense_ok = True
                item["label_dense"] = {}
                for name, tensor in targets.items():
                    item["label_dense"][name] = _tensor_stats(tensor, max_elements=500_000)
                    dense_ok = dense_ok and bool(torch.isfinite(tensor.reshape(-1)[:: max(1, tensor.numel() // 500_000)]).all().item())
                expected_dense = [chunk_frames, num_classes, map_height, map_width]
                for name in ("energy", "peak", "distance", "distance_mask"):
                    if list(targets[name].shape) != expected_dense:
                        report["summary"]["shape_failures"] += 1
                        fail(f"label_{name}_shape", f"got {list(targets[name].shape)}, expected {expected_dense}")
                if list(targets["activity"].shape) != [chunk_frames, num_classes]:
                    report["summary"]["shape_failures"] += 1
                    fail("label_activity_shape", f"got {list(targets['activity'].shape)}")
                if not dense_ok:
                    report["summary"]["non_finite_failures"] += 1
                    fail("label_dense_non_finite", str(label_path))

        if len(report["samples"]) < args.max_report_samples:
            report["samples"].append(item)

    report["ok"] = not report["failures"]
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "cache_inspection.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    console_report = {
        "ok": report["ok"],
        "config": report["config"],
        "effective_sequences": report["effective_sequences"],
        "effective_split_counts": report["effective_split_counts"],
        "excluded_split_counts": report["excluded_split_counts"],
        "checks": report["checks"],
        "audio_manifest": report["audio_manifest"],
        "visual_manifest": report["visual_manifest"],
        "label_manifest": report["label_manifest"],
        "summary": report["summary"],
        "num_failures": len(report["failures"]),
        "num_warnings": len(report["warnings"]),
        "warning_sample": report["warnings"][:10],
        "report_path": str(docs / "cache_inspection.json"),
    }
    print(json.dumps(console_report, indent=2, default=str))
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
