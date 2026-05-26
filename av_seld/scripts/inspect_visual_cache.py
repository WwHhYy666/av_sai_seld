from __future__ import annotations

import argparse
import json
from pathlib import Path

from av_seld.data.video_features import detect_visual_cache_root, inspect_npz
from av_seld.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max_files", type=int, default=5)
    parser.add_argument("--output", default="docs/visual_cache_report.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = detect_visual_cache_root(cfg)
    report = {"visual_cache_root": str(root) if root else None, "files": []}
    if root:
        for path in sorted(root.rglob("*.npz"))[: args.max_files]:
            report["files"].append(inspect_npz(path))
    out = Path(cfg["project_root"]) / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
