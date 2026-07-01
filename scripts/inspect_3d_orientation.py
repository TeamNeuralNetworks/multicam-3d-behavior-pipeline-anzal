#!/usr/bin/env python3
"""Generate a rotatable one-panel 3D pose viewer for orientation tuning.

Usage:
    python scripts/inspect_3d_orientation.py path/to/pose-3d.csv --output view.html

Open the HTML in a browser, rotate the plot until it looks anatomically right,
then copy the camera JSON shown below the plot and paste it back into Codex.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np

from behavior_pipeline.analytics.kinematics import (
    DEFAULT_BODYPARTS,
    _infer_bodyparts,
    _load_coords,
    _orient_coords_for_display,
    _skeleton_edges,
)


def _sample_indices(num_frames: int, max_points: int) -> np.ndarray:
    if num_frames <= max_points:
        return np.arange(num_frames, dtype=int)
    return np.unique(np.linspace(0, num_frames - 1, max_points).astype(int))


def _finite_sample(points: np.ndarray, indices: np.ndarray) -> np.ndarray:
    sampled = points[indices]
    return sampled[np.isfinite(sampled).all(axis=1)]


def _bodypart_color(bodypart: str) -> str:
    name = bodypart.lower()
    if any(token in name for token in ("head", "bar", "nose", "snout")):
        return "#111111"
    if "left" in name:
        return "#2563eb"
    if "right" in name:
        return "#16a34a"
    if "toe" in name or "paw" in name:
        return "#7c3aed"
    return "#64748b"


def _plotly_traces(coords: dict[str, np.ndarray], bodyparts: list[str], indices: np.ndarray) -> list[dict]:
    traces: list[dict] = []
    for bodypart in bodyparts:
        pts = _finite_sample(coords[bodypart], indices)
        if len(pts) == 0:
            continue
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines+markers",
                "name": bodypart,
                "x": pts[:, 0].round(6).tolist(),
                "y": pts[:, 1].round(6).tolist(),
                "z": pts[:, 2].round(6).tolist(),
                "line": {"color": _bodypart_color(bodypart), "width": 3},
                "marker": {"color": _bodypart_color(bodypart), "size": 2, "opacity": 0.75},
            }
        )

    medians = {
        bp: np.nanmedian(coords[bp][np.isfinite(coords[bp]).all(axis=1)], axis=0)
        for bp in bodyparts
        if np.isfinite(coords[bp]).all(axis=1).any()
    }
    for left, right in _skeleton_edges(bodyparts):
        if left not in medians or right not in medians:
            continue
        a = medians[left]
        b = medians[right]
        traces.append(
            {
                "type": "scatter3d",
                "mode": "lines",
                "name": f"{left} -> {right}",
                "x": [float(a[0]), float(b[0])],
                "y": [float(a[1]), float(b[1])],
                "z": [float(a[2]), float(b[2])],
                "line": {"color": "#94a3b8", "width": 5},
                "showlegend": False,
            }
        )
    return traces


def _summary(coords: dict[str, np.ndarray], bodyparts: list[str]) -> dict:
    out = {}
    for bodypart in bodyparts:
        finite = coords[bodypart][np.isfinite(coords[bodypart]).all(axis=1)]
        if len(finite) == 0:
            continue
        out[bodypart] = {
            "median_xyz": np.nanmedian(finite, axis=0).round(6).tolist(),
            "min_xyz": np.nanmin(finite, axis=0).round(6).tolist(),
            "max_xyz": np.nanmax(finite, axis=0).round(6).tolist(),
        }
    return out


def _write_html(
    output: Path,
    input_csv: Path,
    traces: list[dict],
    summary: dict,
    mode: str,
    num_frames: int,
    sampled_frames: int,
) -> None:
    payload = {
        "input_csv": str(input_csv.resolve()),
        "mode": mode,
        "num_frames": num_frames,
        "sampled_frames": sampled_frames,
        "bodypart_summary": summary,
    }
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>3D Pose Orientation Inspector</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 18px; color: #111827; }}
    #plot {{ width: min(1200px, 96vw); height: 760px; }}
    textarea {{ width: min(1200px, 96vw); height: 220px; font-family: monospace; font-size: 12px; }}
    button {{ margin: 8px 8px 8px 0; padding: 8px 12px; }}
    .meta {{ color: #475569; max-width: 1100px; line-height: 1.35; }}
  </style>
</head>
<body>
  <h2>3D Pose Orientation Inspector</h2>
  <p class="meta">
    Rotate/pan/zoom the plot until headbar, toes, and left/right orientation look correct.
    Then press <b>Copy current view JSON</b> and paste that JSON back into Codex.
  </p>
  <div id="plot"></div>
  <button id="copy">Copy current view JSON</button>
  <button id="download">Download view JSON</button>
  <textarea id="view-json" spellcheck="false"></textarea>

  <script>
    const traces = {json.dumps(traces)};
    const basePayload = {json.dumps(payload, indent=2)};
    const layout = {{
      title: `${{basePayload.mode}} pose view: ${{basePayload.input_csv}}`,
      scene: {{
        xaxis: {{ title: "X" }},
        yaxis: {{ title: "Y" }},
        zaxis: {{ title: "Z" }},
        aspectmode: "data",
        camera: {{
          eye: {{x: 1.8, y: 1.8, z: 1.2}},
          up: {{x: 0, y: 0, z: 1}},
          center: {{x: 0, y: 0, z: 0}}
        }}
      }},
      margin: {{l: 0, r: 0, b: 0, t: 45}},
      legend: {{orientation: "h"}}
    }};
    const config = {{responsive: true, displaylogo: false}};
    const gd = document.getElementById("plot");
    const box = document.getElementById("view-json");

    function currentPayload() {{
      const scene = gd._fullLayout.scene;
      return {{
        ...basePayload,
        plotly_camera: scene.camera,
        axis_ranges: {{
          x: scene.xaxis.range,
          y: scene.yaxis.range,
          z: scene.zaxis.range
        }},
        note: "Paste this JSON into Codex so the renderer can be matched to this real-data view."
      }};
    }}

    function refreshBox() {{
      box.value = JSON.stringify(currentPayload(), null, 2);
    }}

    Plotly.newPlot(gd, traces, layout, config).then(refreshBox);
    gd.on("plotly_relayout", refreshBox);

    document.getElementById("copy").onclick = async () => {{
      refreshBox();
      await navigator.clipboard.writeText(box.value);
    }};

    document.getElementById("download").onclick = () => {{
      refreshBox();
      const blob = new Blob([box.value], {{type: "application/json"}});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "3d_pose_view.json";
      a.click();
      URL.revokeObjectURL(url);
    }};
  </script>
</body>
</html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a rotatable HTML viewer for one pose-3d CSV.")
    parser.add_argument("input_csv", type=Path, help="Anipose pose-3d CSV to inspect.")
    parser.add_argument("--output", type=Path, default=Path("outputs/3d_orientation_inspector.html"))
    parser.add_argument("--bodyparts", nargs="*", default=None, help="Bodyparts to include. Defaults to CSV bodyparts.")
    parser.add_argument("--max-points", type=int, default=2500, help="Maximum sampled frames per bodypart.")
    parser.add_argument(
        "--display-oriented",
        action="store_true",
        help="Apply the current pipeline display-orientation correction before showing the plot.",
    )
    args = parser.parse_args()

    bodyparts = args.bodyparts
    if bodyparts is None:
        inferred = _infer_bodyparts(args.input_csv)
        bodyparts = inferred or DEFAULT_BODYPARTS

    coords, num_frames = _load_coords(args.input_csv, bodyparts)
    mode = "display-oriented" if args.display_oriented else "raw"
    if args.display_oriented:
        coords = _orient_coords_for_display(coords, bodyparts)

    indices = _sample_indices(num_frames, max(1, args.max_points))
    traces = _plotly_traces(coords, bodyparts, indices)
    _write_html(
        output=args.output,
        input_csv=args.input_csv,
        traces=traces,
        summary=_summary(coords, bodyparts),
        mode=mode,
        num_frames=num_frames,
        sampled_frames=len(indices),
    )
    print(f"Wrote {args.output}")
    print("Open it in a browser, rotate the plot, then copy the current view JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
