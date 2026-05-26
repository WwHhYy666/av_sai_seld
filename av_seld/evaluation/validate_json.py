from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import pstdev
from typing import Any


def validate_annotation(ann: dict[str, Any], index: int) -> list[str]:
    errors: list[str] = []
    required = ["metadata_frame_index", "category_id", "score", "segmentation"]
    for key in required:
        if key not in ann:
            errors.append(f"annotation {index}: missing `{key}`")
    try:
        frame = int(ann.get("metadata_frame_index"))
        if frame < 0:
            errors.append(f"annotation {index}: negative metadata_frame_index")
    except Exception:
        errors.append(f"annotation {index}: invalid metadata_frame_index")
    try:
        cat = int(ann.get("category_id"))
        if not 0 <= cat <= 12:
            errors.append(f"annotation {index}: category_id outside [0,12]")
    except Exception:
        errors.append(f"annotation {index}: invalid category_id")
    try:
        score = float(ann.get("score"))
        if not 0.0 <= score <= 1.0:
            errors.append(f"annotation {index}: score outside [0,1]")
    except Exception:
        errors.append(f"annotation {index}: invalid score")
    if "distance" in ann:
        try:
            if float(ann["distance"]) < 0:
                errors.append(f"annotation {index}: negative distance")
        except Exception:
            errors.append(f"annotation {index}: invalid distance")
    seg = ann.get("segmentation")
    if not isinstance(seg, list) or not seg:
        errors.append(f"annotation {index}: segmentation must be non-empty list")
        return errors
    for poly_i, poly in enumerate(seg):
        if not isinstance(poly, list) or not poly:
            errors.append(f"annotation {index}: polygon {poly_i} is empty")
            continue
        for point_i, pt in enumerate(poly):
            if not isinstance(pt, list) or len(pt) < 3:
                errors.append(f"annotation {index}: invalid point {point_i}")
                continue
            try:
                x, y, intensity = float(pt[0]), float(pt[1]), float(pt[2])
            except Exception:
                errors.append(f"annotation {index}: non-numeric point {point_i}")
                continue
            if not 0 <= x <= 359:
                errors.append(f"annotation {index}: x outside [0,359]")
            if not 0 <= y <= 179:
                errors.append(f"annotation {index}: y outside [0,179]")
            if not 0 <= intensity <= 1:
                errors.append(f"annotation {index}: intensity outside [0,1]")
    return errors


def validate_file(path: Path) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if set(data.keys()) != {"annotations"}:
        errors.append("top-level JSON must contain exactly one key: annotations")
    annotations = data.get("annotations")
    if not isinstance(annotations, list):
        errors.append("annotations must be a list")
        return False, errors, {"num_annotations": 0}
    scores = []
    for i, ann in enumerate(annotations):
        if isinstance(ann, dict):
            errors.extend(validate_annotation(ann, i))
            if "score" in ann:
                try:
                    scores.append(float(ann["score"]))
                except Exception:
                    pass
        else:
            errors.append(f"annotation {i}: not a dict")
    stats = {"num_annotations": len(annotations), "score_std": pstdev(scores) if len(scores) > 1 else 0.0}
    if len(scores) > 1 and stats["score_std"] < 1e-8:
        errors.append("all scores appear constant; AP will be degenerate")
    return not errors, errors, stats


def validate_dir(pred_dir: Path) -> dict[str, Any]:
    files = []
    for path in sorted(pred_dir.glob("*.json")):
        if path.name.startswith("eval_summary") or path.name.endswith("_metrics.json"):
            continue
        files.append(path)
    summary = {"pred_dir": str(pred_dir), "num_files": len(files), "valid": True, "files": {}}
    for path in files:
        ok, errors, stats = validate_file(path)
        summary["files"][path.name] = {"valid": ok, "errors": errors, **stats}
        if not ok:
            summary["valid"] = False
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    args = parser.parse_args()
    summary = validate_dir(Path(args.pred_dir))
    print(json.dumps(summary, indent=2))
    if not summary["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
