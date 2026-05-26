from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from av_seld.utils.geometry import azel_to_px, px_to_azel


def synthetic_event(x: float, y: float, category_id: int = 5) -> dict:
    points = []
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            d2 = dx * dx + dy * dy
            if d2 > 16:
                continue
            points.append([float((x + dx) % 360), float(np.clip(y + dy, 0, 179)), float(np.exp(-0.5 * d2 / 4.0))])
    return {"metadata_frame_index": 0, "category_id": category_id, "score": 0.9, "segmentation": [points]}


def scalar_from_points(event: dict, height: int = 180, width: int = 360) -> np.ndarray:
    canvas = np.zeros((height, width), dtype=np.float32)
    for poly in event.get("segmentation", []) or []:
        for pt in poly:
            x = int(round(float(pt[0]))) % width
            y = int(np.clip(round(float(pt[1])), 0, height - 1))
            canvas[y, x] = max(canvas[y, x], float(pt[2]))
    return canvas


def render_scalar(scalar: np.ndarray) -> Image.Image:
    arr = scalar.astype(np.float32)
    arr = arr / max(float(arr.max()), 1e-6)
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(arr * 120.0, 0, 120).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    for x in range(0, arr.shape[1], 30):
        draw.line((x, 0, x, arr.shape[0] - 1), fill=(45, 51, 63))
    for y in range(0, arr.shape[0], 30):
        draw.line((0, y, arr.shape[1] - 1, y), fill=(45, 51, 63))
    return img


def check_case(name: str, x: float, y: float, out_dir: Path) -> dict:
    event = synthetic_event(x, y)
    scalar = scalar_from_points(event)
    yy, xx = np.unravel_index(int(np.argmax(scalar)), scalar.shape)
    render_scalar(scalar).save(out_dir / f"{name}_render.png")
    wrap_left = float(scalar[:, :8].max())
    wrap_right = float(scalar[:, -8:].max())
    expected_x = int(round(x)) % 360
    expected_y = int(round(y))
    pass_main = abs(int(xx) - expected_x) <= 1 and abs(int(yy) - expected_y) <= 1
    if expected_x == 0:
        pass_wrap = wrap_right > 0.0
    elif expected_x == 359:
        pass_wrap = wrap_left > 0.0
    else:
        pass_wrap = True
    return {
        "case": name,
        "expected_x": expected_x,
        "expected_y": expected_y,
        "argmax_x": int(xx),
        "argmax_y": int(yy),
        "wrap_left_max": wrap_left,
        "wrap_right_max": wrap_right,
        "pass": bool(pass_main and pass_wrap),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Render deterministic coordinate sanity tests.")
    parser.add_argument("--output_dir", default="outputs/coordinate_render_tests")
    args = parser.parse_args()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("center_x180_y90", 180.0, 90.0),
        ("left_boundary_x0_y90", 0.0, 90.0),
        ("right_boundary_x359_y90", 359.0, 90.0),
        ("quarter_x90_y90", 90.0, 90.0),
        ("three_quarter_x270_y90", 270.0, 90.0),
    ]
    results = [check_case(name, x, y, out_dir) for name, x, y in cases]

    azel_checks = []
    for az, el in [(-180, 0), (-90, 0), (0, 0), (90, 0), (179, 0), (0, 45), (0, -45)]:
        x, y = azel_to_px(az, el)
        az2, el2 = px_to_azel(x, y)
        az_err = abs(((az2 - az + 180.0) % 360.0) - 180.0)
        el_err = abs(el2 - el)
        azel_checks.append({"az": az, "el": el, "x": x, "y": y, "az_roundtrip_error": az_err, "el_roundtrip_error": el_err, "pass": az_err < 1e-6 and el_err < 1e-6})

    lines = [
        "# Coordinate Rendering Test Report",
        "",
        f"Output directory: `{out_dir}`",
        "",
        "## Blob Placement",
        "",
        "| case | expected | argmax | wrap left max | wrap right max | pass |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r['case']} | ({r['expected_x']}, {r['expected_y']}) | ({r['argmax_x']}, {r['argmax_y']}) | {r['wrap_left_max']:.3f} | {r['wrap_right_max']:.3f} | {r['pass']} |"
        )
    lines.extend(["", "## Azimuth/Elevation Round Trip", "", "| az | el | x | y | az err | el err | pass |", "| ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
    for r in azel_checks:
        lines.append(
            f"| {r['az']:.1f} | {r['el']:.1f} | {r['x']:.3f} | {r['y']:.3f} | {r['az_roundtrip_error']:.6g} | {r['el_roundtrip_error']:.6g} | {r['pass']} |"
        )
    passed = all(r["pass"] for r in results) and all(r["pass"] for r in azel_checks)
    lines.extend(["", f"Overall pass: {passed}", ""])
    report = out_dir / "coordinate_rendering_test_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
