from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


def _read_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                if value is None or value == "":
                    parsed[key] = value
                    continue
                try:
                    parsed[key] = int(value) if key in {"epoch", "step"} else float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
    return rows


def _last(rows: list[dict[str, Any]], split: str) -> dict[str, Any] | None:
    for row in reversed(rows):
        if row.get("split") == split:
            return row
    return None


def _trend(values: list[float]) -> str:
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if len(vals) < 2:
        return "insufficient"
    first = mean(vals[: max(1, len(vals) // 3)])
    last = mean(vals[-max(1, len(vals) // 3) :])
    delta = last - first
    if abs(delta) < 1e-4:
        return "flat"
    return "down" if delta < 0 else "up"


def _gpu_snapshot() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_used_mb": int(parts[2]),
                "memory_total_mb": int(parts[3]),
                "utilization_percent": int(parts[4]),
            }
        )
    return gpus


def _process_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,etimes,cmd"], text=True, timeout=10)
    except Exception:
        return {"running": False, "matches": []}
    matches = []
    for line in out.splitlines()[1:]:
        if "python -m av_seld.train" in line or "av_seld.train" in line:
            matches.append(line.strip())
    return {"running": bool(matches), "matches": matches}


def _checkpoint_snapshot(run_dir: Path) -> list[dict[str, Any]]:
    ckpts = []
    for path in sorted(run_dir.glob("*.ckpt")):
        stat = path.stat()
        ckpts.append(
            {
                "name": path.name,
                "size_bytes": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
            }
        )
    return ckpts


def _eval_snapshot(run_dir: Path) -> dict[str, Any] | None:
    outputs_root = Path("outputs") / run_dir.name
    candidates = [outputs_root / "eval_summary.json", outputs_root / "pred_json" / "eval_summary.json"]
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return {"path": str(path), **data.get("overall", data)}
    return None


def collect(run_dir: Path, config: str | None = None) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.csv"
    log_path = run_dir / "train.log"
    rows = _read_metrics(metrics_path)
    train_rows = [r for r in rows if r.get("split") == "train"]
    val_rows = [r for r in rows if r.get("split") == "val"]
    latest_train = _last(rows, "train")
    latest_val = _last(rows, "val")
    recent_train = train_rows[-100:]
    recent_val = val_rows[-8:]
    now = time.time()
    log_mtime = log_path.stat().st_mtime if log_path.exists() else None
    metrics_mtime = metrics_path.stat().st_mtime if metrics_path.exists() else None
    process = _process_snapshot()
    log_tail = ""
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-8:])
    warnings: list[str] = []
    for row in rows[-250:]:
        for key in ("loss", "activity", "energy", "dice", "pearson", "peak", "distance", "smoothness"):
            value = row.get(key)
            if isinstance(value, (int, float)) and not math.isfinite(float(value)):
                warnings.append(f"non-finite {key} at step {row.get('step')}")
    if latest_val and len(recent_val) >= 4:
        val_loss_trend = _trend([float(r.get("loss", 0.0)) for r in recent_val])
        val_energy_trend = _trend([float(r.get("energy", 0.0)) for r in recent_val])
        if val_loss_trend == "up" and val_energy_trend == "up":
            warnings.append("recent validation loss and energy trend upward")
    eval_data = _eval_snapshot(run_dir)
    if eval_data:
        if float(eval_data.get("recall", 1.0)) < 0.1:
            warnings.append("formal/quick eval recall is below 0.10")
        if float(eval_data.get("ap50", 1.0)) == 0.0 and float(eval_data.get("mean_iou", 1.0)) == 0.0:
            warnings.append("eval IoU/AP50 are zero")
        if abs(float(eval_data.get("pearson_r", 0.0))) < 0.01:
            warnings.append("eval Pearson r is near zero")
    if log_tail.lower().find("training complete") >= 0:
        running_state = "completed"
    elif process["running"]:
        running_state = "running"
    else:
        running_state = "not_running"
    snapshot = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "config": config,
        "state": running_state,
        "process": process,
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
        "seconds_since_log_update": None if log_mtime is None else round(now - log_mtime, 1),
        "seconds_since_metrics_update": None if metrics_mtime is None else round(now - metrics_mtime, 1),
        "num_metric_rows": len(rows),
        "current_epoch": latest_train.get("epoch") if latest_train else latest_val.get("epoch") if latest_val else None,
        "current_step": latest_train.get("step") if latest_train else latest_val.get("step") if latest_val else None,
        "latest_train": latest_train,
        "latest_val": latest_val,
        "recent_step_time_mean": mean([float(r["step_time"]) for r in recent_train if isinstance(r.get("step_time"), (int, float))]) if recent_train else None,
        "recent_data_time_mean": mean([float(r["data_time"]) for r in recent_train if isinstance(r.get("data_time"), (int, float))]) if recent_train else None,
        "trends": {
            "train_loss": _trend([float(r.get("loss", 0.0)) for r in recent_train]),
            "val_loss": _trend([float(r.get("loss", 0.0)) for r in recent_val]),
            "val_energy": _trend([float(r.get("energy", 0.0)) for r in recent_val]),
            "val_peak": _trend([float(r.get("peak", 0.0)) for r in recent_val]),
            "val_pearson_loss": _trend([float(r.get("pearson", 0.0)) for r in recent_val]),
            "val_distance": _trend([float(r.get("distance", 0.0)) for r in recent_val]),
        },
        "gpu": _gpu_snapshot(),
        "checkpoints": _checkpoint_snapshot(run_dir),
        "eval": eval_data,
        "warnings": sorted(set(warnings)),
        "log_tail": log_tail,
    }
    return snapshot


def append_markdown(run_dir: Path, snapshot: dict[str, Any]) -> None:
    path = run_dir / "hourly_monitor.md"
    lines = [
        f"## {snapshot['timestamp']}",
        "",
        f"- state: `{snapshot['state']}`",
        f"- current epoch/step: `{snapshot.get('current_epoch')}` / `{snapshot.get('current_step')}`",
        f"- rows: `{snapshot.get('num_metric_rows')}`",
        f"- seconds since log update: `{snapshot.get('seconds_since_log_update')}`",
        f"- recent step/data time mean: `{snapshot.get('recent_step_time_mean')}` / `{snapshot.get('recent_data_time_mean')}`",
        f"- trends: `{snapshot.get('trends')}`",
        f"- latest train: `{snapshot.get('latest_train')}`",
        f"- latest val: `{snapshot.get('latest_val')}`",
        f"- checkpoints: `{[c['name'] for c in snapshot.get('checkpoints', [])]}`",
        f"- gpu: `{snapshot.get('gpu')}`",
        f"- eval: `{snapshot.get('eval')}`",
        f"- warnings: `{snapshot.get('warnings')}`",
        "",
    ]
    if snapshot.get("log_tail"):
        lines.extend(["Recent log tail:", "", "```text", str(snapshot["log_tail"]), "```", ""])
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def update_json(run_dir: Path, snapshot: dict[str, Any]) -> None:
    path = run_dir / "hourly_monitor.json"
    history: list[dict[str, Any]] = []
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            history = list(data.get("history", []))
        except Exception:
            history = []
    history.append(snapshot)
    path.write_text(json.dumps({"history": history}, indent=2, default=str), encoding="utf-8")


def maybe_write_diagnosis(run_dir: Path, snapshot: dict[str, Any]) -> None:
    warnings = snapshot.get("warnings") or []
    if not warnings:
        return
    path = run_dir / "training_issue_diagnosis.md"
    if path.exists():
        return
    lines = [
        "# Training Issue Diagnosis",
        "",
        f"Generated: {snapshot['timestamp']}",
        "",
        "## Evidence",
        "",
    ]
    lines.extend(f"- {item}" for item in warnings)
    lines.extend(
        [
            "",
            "## Current Metrics",
            "",
            f"- latest train: `{snapshot.get('latest_train')}`",
            f"- latest val: `{snapshot.get('latest_val')}`",
            f"- eval: `{snapshot.get('eval')}`",
            "",
            "## Recommended Intervention",
            "",
            "- Do not resume this checkpoint blindly past the observed validation optimum.",
            "- Prefer checkpoint selection by `best_composite.ckpt` / `best_energy.ckpt` / `best_pearson.ckpt` over `last.ckpt`.",
            "- For a follow-up run, tune recall thresholds and loss balance, and consider early stopping around the best validation epoch.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--interval_seconds", type=int, default=3600)
    parser.add_argument("--max_hours", type=float, default=24.0)
    parser.add_argument("--auto_diagnose", default="false")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser()
    deadline = time.time() + float(args.max_hours) * 3600.0
    auto_diagnose = str(args.auto_diagnose).lower() in {"1", "true", "yes", "y"}
    while True:
        snapshot = collect(run_dir, args.config)
        append_markdown(run_dir, snapshot)
        update_json(run_dir, snapshot)
        if auto_diagnose:
            maybe_write_diagnosis(run_dir, snapshot)
        print(json.dumps(snapshot, indent=2, default=str))
        if args.once or snapshot["state"] == "completed" or time.time() >= deadline:
            break
        time.sleep(max(1, int(args.interval_seconds)))


if __name__ == "__main__":
    main()
