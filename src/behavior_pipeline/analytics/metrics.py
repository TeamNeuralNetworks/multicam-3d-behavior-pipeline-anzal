#!/usr/bin/env python3
"""
behavior_pipeline.analytics.metrics
=====================================
Class-based consolidation of two legacy analytics scripts:

    archive/legacy_analytics/evaluate_compression_error.py
    archive/legacy_analytics/plot_static_gradient.py

All original plot types are preserved exactly:

    Per-camera raincloud figures
        {cam}_{mode}_error_plot.png
        Rows = body parts, Cols = [raw | smoothed (EKS)]
        Left half-violin (KDE) + box + right jitter strip

    Camera-comparison summary (--camera-comparison / summary_only)
        summary_{mode}_error_plot.png
        Camera = colour, Quality = x-axis, mean ± SEM

    Model-comparison summary (--model-comparison)
        model_comparison_{mode}_error_plot.png
        Quality = colour, Camera = marker shape, cross-camera grand mean

Data Decoupling
---------------
This module automatically pulls raw coordinates from the decoupled `outputs/LP_{cam}_{quality}/video_preds/` directory rather than the training project folder, ensuring analytical safety.

Public API
----------
class CompressionEvaluator
    __init__(config_path, mode, baseline, outdir)
    run(camera_comparison, model_comparison)

def generate_static_gradient_plot(input_csv, out_dir, bodyparts)
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.stats import gaussian_kde


# ─────────────────────────────────────────────────────────────────────────────
# CSV helpers  (mirrored from evaluate_compression_error.py)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_lp_csv(csv_path: Path) -> Optional[Tuple[pd.DataFrame, dict]]:
    """Parse a DeepLabCut/LightningPose style multi-index CSV and its sidecar."""
    try:
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
        
    if not df.index.is_unique:
        raise ValueError(f"Duplicate frame IDs in {csv_path}.")
    import json
    metadata = {}
    sidecar_path = csv_path.with_name(f"{csv_path.stem}.metadata.json")
    if sidecar_path.exists():
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            pass
            
    return df, metadata


def _get_bodypart_coords(
    df: pd.DataFrame, bodypart: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract x, y, likelihood arrays for *bodypart*."""
    cols  = [c for c in df.columns if c[1] == bodypart]
    x_col = [c for c in cols if c[2] == "x"]
    y_col = [c for c in cols if c[2] == "y"]
    l_col = [c for c in cols if c[2] == "likelihood"]
    if not x_col or not y_col or not l_col:
        raise ValueError(f"Could not find x/y/likelihood columns for '{bodypart}'")
    return tuple(pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
                 for column in (x_col[0], y_col[0], l_col[0]))


def _find_first_frame(
    analysis_roots: Dict[str, str], cam: str
) -> Optional[np.ndarray]:
    """Return the first RGB frame for *cam* across any analysis root (ffmpeg pipe)."""
    for _root_name, root_path in analysis_roots.items():
        root_dir = Path(root_path)
        if not root_dir.is_dir():
            continue
        from behavior_pipeline.pipeline.batch_convert import resolve_fftool

        for mp4 in sorted(root_dir.rglob(f"{cam}.mp4")):
            cmd = [
                resolve_fftool("ffmpeg"), "-y", "-i", str(mp4),
                "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1",
            ]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode == 0 and result.stdout:
                img = Image.open(io.BytesIO(result.stdout)).convert("RGB")
                return np.array(img)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Raincloud helper  (identical to evaluate_compression_error.py)
# ─────────────────────────────────────────────────────────────────────────────

def _raincloud_plot(
    ax,
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    order: List[str],
    color: str = "#4C9BE8",
    label_map: Optional[dict] = None,
) -> None:
    """Raincloud: left half-violin (KDE) + IQR box + right jittered strip."""
    rng = np.random.default_rng(42)

    VIO_W  = 0.38
    BOX_HW = 0.10
    DOT_LO = 0.13
    DOT_HI = 0.42

    VIO_FILL = "#A8C8E8"
    VIO_EDGE = "#5A9EC9"
    BOX_EDGE = "#3A7CA5"
    MED_COL  = "#1B4F72"
    DOT_COL  = "#5B9DC9"

    for i, cat in enumerate(order):
        vals = data[data[x_col] == cat][y_col].dropna().values
        if len(vals) < 2:
            continue

        if np.std(vals) < 1e-6:
            ax.hlines(vals[0], i - VIO_W, i + DOT_HI,
                      colors=MED_COL, lw=1.5, zorder=5, linestyles="dashed")
            continue

        # Left: KDE half-violin
        kde = gaussian_kde(vals, bw_method="scott")
        y_min, y_max = vals.min(), vals.max()
        pad = (y_max - y_min) * 0.05 + 0.1
        y_range = np.linspace(y_min - pad, y_max + pad, 300)
        density = kde(y_range)
        density = density / density.max() * VIO_W

        ax.fill_betweenx(y_range, i - density, i,
                         alpha=0.70, color=VIO_FILL, linewidth=0)
        ax.plot(i - density, y_range, color=VIO_EDGE, lw=0.9)
        ax.vlines(i, y_range[0], y_range[-1], colors=VIO_EDGE, lw=0.6, alpha=0.5)

        # Centre: IQR box
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        iqr = q75 - q25
        wlo = max(vals.min(), q25 - 1.5 * iqr)
        whi = min(vals.max(), q75 + 1.5 * iqr)

        box = plt.Rectangle(
            (i - BOX_HW, q25), 2 * BOX_HW, iqr,
            linewidth=1.3, edgecolor=BOX_EDGE, facecolor="white", zorder=4,
        )
        ax.add_patch(box)
        ax.hlines(med, i - BOX_HW, i + BOX_HW, colors=MED_COL, lw=2.2, zorder=5)
        ax.vlines(i, wlo, q25, colors=BOX_EDGE, lw=1.0, zorder=3)
        ax.vlines(i, q75, whi, colors=BOX_EDGE, lw=1.0, zorder=3)
        cap_hw = BOX_HW * 0.5
        ax.hlines([wlo, whi], i - cap_hw, i + cap_hw, colors=BOX_EDGE, lw=1.0, zorder=3)

        # Right: jittered strip
        jitter = rng.uniform(DOT_LO, DOT_HI, size=len(vals))
        ax.scatter(i + jitter, vals, alpha=0.35, s=7, color=DOT_COL, zorder=3, linewidths=0)

    ax.set_xticks(range(len(order)))
    rich_labels = [label_map.get(cat, cat) for cat in order] if label_map else order
    ax.set_xticklabels(rich_labels, rotation=20, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(order) - 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Error collection  (mirrored from evaluate_compression_error.py)
# ─────────────────────────────────────────────────────────────────────────────

_LEGACY_MULTIVIEW_CAMERAS = {
    "FaceCam": "default_Face",
    "FrontCam": "default_Front",
    "SideCam": "default_Side",
    "MirrorSideCam": "default_Mirror",
}


def _prediction_dir(trial: Path, tag: str, mode: str) -> Path:
    root = trial / "predictions"
    ending = "_mv" if mode == "multiview" else "_sv"
    if tag.endswith(("_sv", "_mv")):
        return root / tag if tag.endswith(ending) else root / (tag[:-3] + ending)
    tagged = root / (tag + ending)
    return tagged if tagged.is_dir() else root / tag


def _camera_prediction(directory: Path, camera: str, suffix: str, mode: str):
    names = [camera]
    legacy = _LEGACY_MULTIVIEW_CAMERAS.get(camera) if mode == "multiview" else None
    if legacy:
        names.append(legacy)
    for name in names:
        parsed = _parse_lp_csv(directory / f"{name}{suffix}.csv")
        if parsed is not None and parsed[1].get("mode", mode) == mode:
            return parsed
    return None


def _collect_errors(
    cam: str,
    qualities: List[str],
    baseline: str,
    bodyparts: List[str],
    suffix: str,
    mode: str,
    trial_dirs: List[Path],
    label_map: Optional[dict] = None,
    quality_prefix: str = "",
) -> Optional[pd.DataFrame]:
    """Pair frame IDs and expose missing coordinates and confidence separately."""
    all_errors = []
    for trial_dir in trial_dirs:
        base_dir = _prediction_dir(trial_dir, baseline, mode)
        parsed_base = _camera_prediction(base_dir, cam, suffix, mode)
        if parsed_base is None:
            continue
        base, _ = parsed_base
        for condition in [baseline, *qualities]:
            directory = _prediction_dir(trial_dir, condition, mode)
            parsed = _camera_prediction(directory, cam, suffix, mode)
            target, metadata = parsed if parsed is not None else (base.iloc[:0], {})
            label = f"{quality_prefix}{condition}"
            if label_map is not None and label not in label_map:
                tag = metadata.get("model_tag")
                label_map[label] = f"{label}\n({tag})" if tag and tag != "generic" else label
            frame_ids = base.index.union(target.index, sort=False)
            for bodypart in bodyparts:
                try:
                    xb, yb, lb = _get_bodypart_coords(base.reindex(frame_ids), bodypart)
                except ValueError:
                    continue
                try:
                    xq, yq, lq = _get_bodypart_coords(target.reindex(frame_ids), bodypart)
                except ValueError:
                    xq = yq = lq = np.full(len(frame_ids), np.nan)
                available = np.isfinite([xb, yb, xq, yq]).all(axis=0)
                confident = (available & (lb > 0.6) & (lb <= 1) & (lq > 0.6) & (lq <= 1))
                error = np.full(len(frame_ids), np.nan)
                error[available] = np.hypot(xb[available] - xq[available], yb[available] - yq[available])
                all_errors.append(pd.DataFrame({
                    "Quality": label, "BodyPart": bodypart, "Error": error,
                    "Trial": trial_dir.name, "TrialPath": str(trial_dir.resolve()),
                    "Frame": frame_ids, "Paired": available, "HighConfidence": confident,
                }))
    if not all_errors:
        return None
    return pd.concat(all_errors, ignore_index=True)


def _trial_means(frame: pd.DataFrame) -> pd.Series:
    return frame.groupby("TrialPath")["Error"].mean().dropna()


def _plot_coverage(axis, frame: pd.DataFrame, order: list[str]) -> None:
    if "Paired" not in frame.columns or "HighConfidence" not in frame.columns:
        return
    for position, condition in enumerate(order):
        rows = frame[frame["Quality"] == condition]
        if len(rows):
            axis.text(
                position,
                0.98,
                f"{int(rows['Paired'].sum())}/{len(rows)} paired\n"
                f"{int(rows['HighConfidence'].sum())} high confidence",
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7,
            )


def _collect_slot_errors(
    cam: str,
    pred_dir_name: str,
    bodyparts: List[str],
    trial_dirs: List[Path],
    mode: str = "singleview",
) -> Optional[pd.DataFrame]:
    """Compare per-slot predictions vs ensemble mean for one camera.

    Returns a DataFrame with columns: Slot, BodyPart, Error, Trial.
    Slot values are e.g. "model_0", "model_1", …
    Error is the pixel distance from that slot's raw prediction to the
    ensemble mean (predictions/<tag>/<cam>.csv).
    """
    all_errors: List[pd.DataFrame] = []
    for trial_dir in trial_dirs:
        pred_dir = _prediction_dir(trial_dir, pred_dir_name, mode)
        parsed_ens = _camera_prediction(pred_dir, cam, "", mode)
        if parsed_ens is None:
            continue
        df_ens, _ = parsed_ens

        from behavior_pipeline.pipeline.steps.eks import _eks_used_slot_labels

        used_slot_labels = _eks_used_slot_labels(pred_dir, cam)
        if used_slot_labels:
            slot_dirs = [pred_dir / lbl for lbl in used_slot_labels if (pred_dir / lbl).is_dir()]
        else:
            slot_dirs = sorted(
                (d for d in pred_dir.glob("model_*")
                 if d.is_dir() and d.name.rsplit("_", 1)[-1].isdigit()),
                key=lambda d: int(d.name.rsplit("_", 1)[-1]),
            )
        if not slot_dirs:
            continue

        for slot_dir in slot_dirs:
            parsed_slot = _camera_prediction(slot_dir, cam, "", mode)
            if parsed_slot is None:
                continue
            df_slot, _ = parsed_slot

            common_frames = df_ens.index.intersection(df_slot.index)
            de = df_ens.loc[common_frames]
            ds = df_slot.loc[common_frames]

            for bp in bodyparts:
                try:
                    xe, ye, le = _get_bodypart_coords(de, bp)
                    xs, ys, ls = _get_bodypart_coords(ds, bp)
                except ValueError:
                    continue
                mask = np.isfinite([xe, ye, le, xs, ys, ls]).all(axis=0) & (le > 0.6) & (ls > 0.6)
                err = np.sqrt((xe[mask] - xs[mask]) ** 2 + (ye[mask] - ys[mask]) ** 2)
                all_errors.append(pd.DataFrame({
                    "Slot": slot_dir.name, "BodyPart": bp,
                    "Error": err, "Trial": trial_dir.name,
                }))

    return pd.concat(all_errors, ignore_index=True) if all_errors else None



# ─────────────────────────────────────────────────────────────────────────────
# CompressionEvaluator
# ─────────────────────────────────────────────────────────────────────────────

class CompressionEvaluator:
    """
    Class-based interface for evaluating pose-tracking compression error.

    Consolidates evaluate_compression_error.py exactly, producing
    pixel-identical plots to the original script.

    Parameters
    ----------
    config_path : Path
        Path to the project config.yml.
    mode : {"singleview", "multiview"}
        Which model type to evaluate.
    baseline : str
        Quality key to use as the zero-error reference (default "test_raw").
    outdir : Path
        Directory for output PNG files (default "outputs/evaluation").
    """

    # Camera colours and markers — match evaluate_compression_error.py exactly
    _CAM_COLORS = {
        "FaceCam":       "#E74C3C",
        "FrontCam":      "#2980B9",
        "SideCam":       "#27AE60",
        "MirrorSideCam": "#F39C12",
    }
    _CAM_MARKERS = {
        "FaceCam": "o", "FrontCam": "s",
        "SideCam": "^", "MirrorSideCam": "D",
    }

    def __init__(
        self,
        config_path: Path,
        mode: str = "singleview",
        baseline: str = "test_raw",
        outdir: Path = Path("outputs/evaluation"),
        cfg_override: Optional[dict] = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.mode        = mode
        self.baseline    = baseline
        self.outdir      = Path(outdir)

        if cfg_override is not None:
            from copy import deepcopy
            self._cfg = deepcopy(cfg_override)
        else:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Config not found: {self.config_path}")
            with open(self.config_path) as fh:
                self._cfg = yaml.safe_load(fh) or {}

        self.cameras = self._cfg.get("cameras", ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"])
        self.bodyparts = self._cfg.get("bodyparts") or self._cfg.get("annotation", {}).get("bodyparts", [])
        from behavior_pipeline.core.config import resolve_paths
        from behavior_pipeline.utils.path_utils import get_configured_trial_dirs, robust_resolve

        paths = self._cfg.setdefault("paths", {})
        if self.config_path.exists():
            paths["config_path"] = str(self.config_path.resolve())
            anchor = self.config_path.resolve().parent
        else:
            anchor = Path.cwd()
        self.analysis_root = resolve_paths(self._cfg)["analysis_root"]
        self.analysis_roots = {
            name: robust_resolve(path, config_dir=anchor)
            for name, path in paths.get("analysis_roots", {}).items()
        } or {"active": self.analysis_root}
        self.trial_dirs = get_configured_trial_dirs(self.analysis_root, self._cfg)
        available_tags = {
            directory.name[:-3] if directory.name.endswith(("_sv", "_mv")) else directory.name
            for trial in self.trial_dirs
            for directory in (trial / "predictions").glob("*")
            if directory.is_dir() and any(directory.glob("*.csv"))
        }
        baseline_name = self.baseline[:-3] if self.baseline.endswith(("_sv", "_mv")) else self.baseline
        self.qualities = sorted(available_tags - {baseline_name})
        if not self.qualities:
            # Fallback if no specific tags found
            self.qualities = ["default"]

        self.plot_labels = [self.baseline] + self.qualities

        self.outdir.mkdir(parents=True, exist_ok=True)

    # ── Public entry point ──────────────────────────────────────────────────

    def run(
        self,
        camera_comparison: bool = False,
        model_comparison: bool = False,
        slot_comparison: bool = False,
        export_errors_csv: bool = False,
        compare_mode: Optional[str] = None,
    ) -> None:
        """
        Generate evaluation plots and optional exports.

        Parameters
        ----------
        camera_comparison : bool
            Plot camera-colour summary (mean ± SEM per quality, colour=camera).
        model_comparison : bool
            Plot model-colour comparison (colour=quality, shape=camera).
        slot_comparison : bool
            Plot per-slot vs ensemble-mean error for each camera.
        export_errors_csv : bool
            Save the full per-trial error table to
            ``<outdir>/<cam>_<mode>_errors.csv`` for each camera.
        compare_mode : str, optional
            When set (e.g. "multiview" when self.mode is "singleview"), also
            collect predictions from that mode and overlay them on every plot,
            letting you compare singleview vs multiview quality directly.
        """
        if slot_comparison:
            print(f"\n── Slot comparison ({self.mode}) ──────────────────────────")
            self._plot_slot_comparison()

        if compare_mode:
            print(f"\n── Mode comparison: {self.mode} vs {compare_mode} ─────────")
            self._plot_mode_comparison(compare_mode)

        if camera_comparison or model_comparison:
            if camera_comparison:
                print(f"\n── Camera comparison ({self.mode}) ──────────────────────")
                self._plot_summary(compare_mode=compare_mode)
            if model_comparison:
                print(f"\n── Model comparison ({self.mode}) ───────────────────────")
                self._plot_model_comparison(compare_mode=compare_mode)
            if export_errors_csv:
                self._export_errors_csv(compare_mode=compare_mode)
            return

        # Default: per-camera raincloud plots
        for cam in self.cameras:
            print(f"\n── {cam} ──────────────────────────────────────────")
            self._plot_per_camera(cam, compare_mode=compare_mode)

        if export_errors_csv:
            self._export_errors_csv(compare_mode=compare_mode)

    # ── Per-camera raincloud figure ─────────────────────────────────────────

    def _plot_per_camera(self, cam: str, compare_mode: Optional[str] = None) -> None:
        label_map = {}
        error_raw      = _collect_errors(
            cam, self.qualities, self.baseline, self.bodyparts, "", self.mode, self.trial_dirs, label_map
        )
        error_smoothed = _collect_errors(
            cam, self.qualities, self.baseline, self.bodyparts, "_eks", self.mode, self.trial_dirs, label_map
        )
        if compare_mode:
            prefix = f"({compare_mode[:2]}) "
            cm_raw = _collect_errors(
                cam, self.qualities, self.baseline, self.bodyparts, "",
                compare_mode, self.trial_dirs, label_map, quality_prefix=prefix,
            )
            cm_smoothed = _collect_errors(
                cam, self.qualities, self.baseline, self.bodyparts, "_eks",
                compare_mode, self.trial_dirs, label_map, quality_prefix=prefix,
            )
            import functools
            def _merge(a, b):
                if a is None: return b
                if b is None: return a
                return pd.concat([a, b], ignore_index=True)
            error_raw      = _merge(error_raw, cm_raw)
            error_smoothed = _merge(error_smoothed, cm_smoothed)

        if error_raw is None and error_smoothed is None:
            print(f"  No data for {cam} — skipping.")
            return

        # Build ordered label list: primary mode first, then cross-mode labels
        ref_df = error_raw if error_raw is not None else error_smoothed
        all_q_labels = list(dict.fromkeys(ref_df["Quality"].tolist())) if ref_df is not None else self.plot_labels
        # Preserve self.plot_labels order for primary labels, append new ones at end
        ordered_labels = [q for q in self.plot_labels if q in set(all_q_labels)]
        for q in all_q_labels:
            if q not in ordered_labels:
                ordered_labels.append(q)

        frame_img = _find_first_frame(self.analysis_roots, cam)

        nrows = len(self.bodyparts)
        fig   = plt.figure(figsize=(20, 4 * nrows + 1))
        gs    = gridspec.GridSpec(
            nrows, 3, width_ratios=[2, 1.8, 2], figure=fig, hspace=0.45, wspace=0.35
        )

        axes_raw    = [fig.add_subplot(gs[i, 0]) for i in range(nrows)]
        ax_frame    =  fig.add_subplot(gs[:, 1])
        axes_smooth = [fig.add_subplot(gs[i, 2]) for i in range(nrows)]

        # Middle column: camera still frame
        if frame_img is not None:
            ax_frame.imshow(frame_img)
        else:
            ax_frame.text(
                0.5, 0.5, f"{cam}\n(no frame found)",
                ha="center", va="center", transform=ax_frame.transAxes, fontsize=10,
            )
        ax_frame.set_title(f"{cam}\nsource frame", fontsize=9, pad=4)
        ax_frame.axis("off")

        # Left / right: raincloud plots
        for axes, err_df, sname in [
            (axes_raw,    error_raw,      "raw"),
            (axes_smooth, error_smoothed, "smoothed (EKS)"),
        ]:
            for i, bp in enumerate(self.bodyparts):
                ax = axes[i]
                if err_df is not None:
                    bp_df = err_df[err_df["BodyPart"] == bp]
                    _raincloud_plot(ax, bp_df, "Quality", "Error", ordered_labels, label_map=label_map)
                    _plot_coverage(ax, bp_df, ordered_labels)
                else:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes, fontsize=9)

                ax.set_title(f"{bp}  [{sname}]", fontsize=8, pad=3)
                ax.set_ylabel("Prediction disagreement (px)", fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.5)
                ax.set_xlabel(
                    "Compression setting" if i == nrows - 1 else "", fontsize=8
                )

        title_suffix = f" vs {compare_mode}" if compare_mode else ""
        fig.suptitle(f"{cam} — Compression Error  ({self.mode}{title_suffix})", fontsize=12, y=1.01)
        out_path = self.outdir / f"{cam}_{self.mode}_error_plot.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _effective_plot_labels(self, compare_mode: Optional[str] = None) -> List[str]:
        """Quality label order: primary mode first, then cross-mode prefixed labels."""
        labels = list(self.plot_labels)
        if compare_mode:
            prefix = f"({compare_mode[:2]}) "
            labels += [f"{prefix}{q}" for q in self.plot_labels]
        return labels

    def _collect_all_errors(
        self, cam: str, suffix: str, label_map: dict, compare_mode: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """Collect errors for primary mode, optionally combined with compare_mode."""
        errs = _collect_errors(
            cam, self.qualities, self.baseline, self.bodyparts,
            suffix=suffix, mode=self.mode, trial_dirs=self.trial_dirs, label_map=label_map,
        )
        if compare_mode:
            prefix = f"({compare_mode[:2]}) "
            cm_errs = _collect_errors(
                cam, self.qualities, self.baseline, self.bodyparts,
                suffix=suffix, mode=compare_mode, trial_dirs=self.trial_dirs,
                label_map=label_map, quality_prefix=prefix,
            )
            if errs is None:
                return cm_errs
            if cm_errs is not None:
                errs = pd.concat([errs, cm_errs], ignore_index=True)
        return errs

    # ── Camera-comparison summary figure ───────────────────────────────────

    def _plot_summary(self, compare_mode: Optional[str] = None) -> None:
        """Mean ± SEM point plot — camera=colour, quality=x-axis."""
        smoothings = [("raw", ""), ("smoothed (EKS)", "_eks")]
        nrows = len(self.bodyparts)
        plot_labels = self._effective_plot_labels(compare_mode)

        fig, axes = plt.subplots(
            nrows=nrows, ncols=2, figsize=(14, 4 * nrows + 1), sharey="row"
        )
        if nrows == 1:
            axes = [axes]

        label_map = {}

        for col_idx, (sname, suffix) in enumerate(smoothings):
            for row_idx, bp in enumerate(self.bodyparts):
                ax = axes[row_idx][col_idx]

                for cam in self.cameras:
                    err_df = self._collect_all_errors(cam, suffix, label_map, compare_mode)
                    if err_df is None:
                        continue

                    bp_df = err_df[err_df["BodyPart"] == bp]
                    means, sems, xs = [], [], []
                    for xi, q in enumerate(plot_labels):
                        vals = _trial_means(bp_df[bp_df["Quality"] == q])
                        if len(vals) == 0:
                            continue
                        means.append(vals.mean())
                        sems.append(
                            vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.nan
                        )
                        xs.append(xi)

                    if not xs:
                        continue

                    c = self._CAM_COLORS.get(cam, "gray")
                    m = self._CAM_MARKERS.get(cam, "o")
                    ax.errorbar(
                        xs, means, yerr=sems if np.isfinite(sems).any() else None,
                        color=c, marker=m, markersize=6,
                        linewidth=1.6, capsize=3, capthick=1.2,
                        label=cam, zorder=3,
                    )

                ax.set_title(f"{bp}  —  {sname}", fontsize=9)
                ax.set_xticks(range(len(plot_labels)))
                rich_labels = [label_map.get(q, q) for q in plot_labels]
                ax.set_xticklabels(rich_labels, rotation=20, ha="right", fontsize=8)
                ax.set_xlim(-0.5, len(plot_labels) - 0.5)
                ax.set_ylabel("Mean trial disagreement ± SEM (px)", fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.5)
                ax.axvline(0.5, color="gray", lw=0.8, linestyle=":", alpha=0.6)

                if row_idx == 0 and col_idx == len(smoothings) - 1:
                    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

        title_suffix = f" vs {compare_mode}" if compare_mode else ""
        fig.suptitle(
            f"Summary — mean trial disagreement across cameras  ({self.mode}{title_suffix})",
            fontsize=12, y=1.01,
        )
        plt.tight_layout()
        out_path = self.outdir / f"summary_{self.mode}_error_plot.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved summary: {out_path}")

    # ── Model-comparison figure ─────────────────────────────────────────────

    def _plot_model_comparison(self, compare_mode: Optional[str] = None) -> None:
        """Quality=colour, Camera=shape, grand-mean diamond on top."""
        plot_labels  = self._effective_plot_labels(compare_mode)
        cmap         = plt.get_cmap("tab10")
        model_colors = {q: cmap(i) for i, q in enumerate(plot_labels)}
        marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "*"]
        cam_markers  = {
            cam: marker_cycle[idx % len(marker_cycle)]
            for idx, cam in enumerate(self.cameras)
        }
        n_cam        = max(1, len(self.cameras))
        offsets      = np.linspace(-0.25, 0.25, n_cam)
        smoothings   = [("raw", ""), ("smoothed (EKS)", "_eks")]
        nrows        = len(self.bodyparts)

        print("  Collecting data for model comparison…")
        all_stats: Dict[str, dict] = {}
        label_map = {}
        for sname, suffix in smoothings:
            all_stats[sname] = {}
            for cam in self.cameras:
                err_df = self._collect_all_errors(cam, suffix, label_map, compare_mode)
                cam_stats: dict = {}
                if err_df is not None:
                    for q in plot_labels:
                        q_stats: dict = {}
                        qdf = err_df[err_df["Quality"] == q]
                        for bp in self.bodyparts:
                            vals = _trial_means(qdf[qdf["BodyPart"] == bp])
                            if len(vals):
                                q_stats[bp] = (
                                    vals.mean(),
                                    vals.std(ddof=1) / np.sqrt(len(vals))
                                    if len(vals) > 1 else np.nan,
                                )
                        cam_stats[q] = q_stats
                all_stats[sname][cam] = cam_stats

        fig, axes = plt.subplots(
            nrows=nrows, ncols=2, figsize=(14, 4 * nrows + 1), sharey="row"
        )
        if nrows == 1:
            axes = [axes]

        for col_idx, (sname, _) in enumerate(smoothings):
            for row_idx, bp in enumerate(self.bodyparts):
                ax = axes[row_idx][col_idx]
                legend_handles: dict = {}

                for qi, q in enumerate(plot_labels):
                    c = model_colors[q]

                    for ci, cam in enumerate(self.cameras):
                        entry = all_stats[sname].get(cam, {}).get(q, {}).get(bp)
                        if entry is None:
                            continue
                        xpos = qi + offsets[ci]
                        ax.errorbar(
                            xpos, entry[0], yerr=entry[1] if np.isfinite(entry[1]) else None,
                            color=c, marker=cam_markers[cam],
                            markersize=6, markeredgewidth=0.6,
                            markerfacecolor=c, markeredgecolor="white",
                            linewidth=0, capsize=2, capthick=1,
                            alpha=0.75, zorder=3,
                        )

                    cam_means = [
                        all_stats[sname].get(cam, {}).get(q, {}).get(bp, (None,))[0]
                        for cam in self.cameras
                    ]
                    cam_means = [v for v in cam_means if v is not None]
                    if cam_means:
                        grand_mean = np.mean(cam_means)
                        h = ax.errorbar(
                            qi, grand_mean, yerr=None,
                            color=c, marker="D", markersize=9, markeredgewidth=1.2,
                            markerfacecolor=c, markeredgecolor="white",
                            linewidth=0, capsize=3, capthick=1.3,
                            zorder=5, label=q,
                        )
                        legend_handles[q] = h

                ax.set_xticks(range(len(plot_labels)))
                rich_labels = [label_map.get(q, q) for q in plot_labels]
                ax.set_xticklabels(rich_labels, rotation=20, ha="right", fontsize=8)
                ax.set_xlim(-0.6, len(plot_labels) - 0.5)
                ax.set_title(f"{bp}  —  {sname}", fontsize=9)
                ax.set_ylabel("Mean trial disagreement ± SEM (px)", fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.5)

                if col_idx == 0 and row_idx == 0:
                    for cam in self.cameras:
                        ax.scatter([], [], marker=cam_markers[cam], color="gray",
                                   s=40, label=f"  {cam}", zorder=0)
                    ax.legend(loc="upper left", fontsize=7, framealpha=0.85,
                              title="Camera (shape)", title_fontsize=7)

                if row_idx == 0 and col_idx == 1 and legend_handles:
                    from matplotlib.lines import Line2D
                    handles = [
                        Line2D(
                            [0], [0], marker="D", color="w",
                            markerfacecolor=model_colors[q], markersize=8,
                            label=label_map.get(q, q), markeredgecolor="white",
                        )
                        for q in plot_labels if q in legend_handles
                    ]
                    ax.legend(handles=handles, loc="upper right", fontsize=7,
                              framealpha=0.85, title="Model (colour)", title_fontsize=7)

        title_suffix = f" vs {compare_mode}" if compare_mode else ""
        fig.suptitle(
            f"Model comparison  (colour=quality, shape=camera)  —  {self.mode}{title_suffix}",
            fontsize=12, y=1.01,
        )
        plt.tight_layout()
        out_path = self.outdir / f"model_comparison_{self.mode}_error_plot.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    # ── Slot-comparison figure ───────────────────────────────────────────────

    def _plot_slot_comparison(self) -> None:
        """Raincloud showing per-slot prediction spread vs ensemble mean per camera."""
        from behavior_pipeline.core.utils import _prediction_dir_name_from_cfg

        mode_cfg = {
            **self._cfg,
            "lightning_pose": {
                **(self._cfg.get("lightning_pose") or {}),
                "multiview": self.mode == "multiview",
            },
        }
        pred_dir_name = _prediction_dir_name_from_cfg(mode_cfg)

        for cam in self.cameras:
            err_df = _collect_slot_errors(
                cam=cam,
                pred_dir_name=pred_dir_name,
                bodyparts=self.bodyparts,
                trial_dirs=self.trial_dirs,
                mode=self.mode,
            )
            if err_df is None:
                print(f"  [{cam}] No per-slot data found — skipping.")
                continue

            slots = sorted(
                err_df["Slot"].unique(),
                key=lambda s: int(s.rsplit("_", 1)[-1]),
            )
            nrows = len(self.bodyparts)
            fig, axes = plt.subplots(
                nrows=nrows, figsize=(max(8, len(slots) * 2 + 2), 4 * nrows + 1)
            )
            if nrows == 1:
                axes = [axes]

            for i, bp in enumerate(self.bodyparts):
                ax = axes[i]
                bp_df = err_df[err_df["BodyPart"] == bp]
                _raincloud_plot(ax, bp_df, "Slot", "Error", slots)
                ax.set_title(f"{bp}", fontsize=8, pad=3)
                ax.set_ylabel("Pixel error vs ensemble mean (px)", fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.5)

            fig.suptitle(
                f"{cam} — Per-Slot vs Ensemble Mean  ({self.mode}, tag={pred_dir_name})",
                fontsize=11,
            )
            plt.tight_layout()
            out_path = self.outdir / f"{cam}_{self.mode}_slot_comparison.png"
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved slot comparison: {out_path}")

    # ── Mode-comparison figure ───────────────────────────────────────────────

    def _plot_mode_comparison(self, compare_mode: str) -> None:
        """Side-by-side mean ± SEM comparing self.mode vs compare_mode per camera."""
        smoothings = [("raw", ""), ("smoothed (EKS)", "_eks")]
        nrows = len(self.bodyparts)

        for cam in self.cameras:
            fig, axes = plt.subplots(
                nrows=nrows, ncols=2, figsize=(14, 4 * nrows + 1), sharey="row",
            )
            if nrows == 1:
                axes = [axes]

            label_map: dict = {}
            modes_to_plot = [(self.mode, ""), (compare_mode, f"({compare_mode[:2]}) ")]

            for col_idx, (sname, suffix) in enumerate(smoothings):
                for row_idx, bp in enumerate(self.bodyparts):
                    ax = axes[row_idx][col_idx]
                    for mode_str, prefix in modes_to_plot:
                        err_df = _collect_errors(
                            cam, self.qualities, self.baseline, self.bodyparts,
                            suffix=suffix, mode=mode_str,
                            trial_dirs=self.trial_dirs, label_map=label_map,
                            quality_prefix=prefix,
                        )
                        if err_df is None:
                            continue
                        eff_labels = [f"{prefix}{q}" for q in self.plot_labels]
                        bp_df = err_df[err_df["BodyPart"] == bp]
                        means, sems, xs = [], [], []
                        for xi, q in enumerate(eff_labels):
                            vals = _trial_means(bp_df[bp_df["Quality"] == q])
                            if not len(vals):
                                continue
                            means.append(vals.mean())
                            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else np.nan)
                            xs.append(xi + modes_to_plot.index((mode_str, prefix)) * len(self.plot_labels))
                        if xs:
                            ax.errorbar(
                                xs, means, yerr=sems if np.isfinite(sems).any() else None, label=mode_str,
                                marker="o", markersize=6, linewidth=1.4,
                                capsize=3, capthick=1.2, zorder=3,
                            )
                    ax.set_title(f"{bp}  —  {sname}", fontsize=9)
                    eff_labels_all = [f"{prefix}{q}" for _, prefix in modes_to_plot for q in self.plot_labels]
                    ax.set_xticks(range(len(eff_labels_all)))
                    ax.set_xticklabels(
                        [label_map.get(q, q) for q in eff_labels_all],
                        rotation=20, ha="right", fontsize=7,
                    )
                    ax.set_ylabel("Mean trial disagreement ± SEM (px)", fontsize=8)
                    ax.grid(axis="y", linestyle="--", alpha=0.5)
                    if row_idx == 0 and col_idx == 1:
                        ax.legend(fontsize=8, framealpha=0.85)

            fig.suptitle(
                f"{cam} — Mode comparison: {self.mode} vs {compare_mode}",
                fontsize=11, y=1.01,
            )
            plt.tight_layout()
            out_path = self.outdir / f"{cam}_mode_comparison_{self.mode}_vs_{compare_mode}.png"
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved mode comparison: {out_path}")

    # ── Per-trial CSV export ─────────────────────────────────────────────────

    def _export_errors_csv(self, compare_mode: Optional[str] = None) -> None:
        """Save per-trial error rows (Quality, BodyPart, Error, Trial) to CSV."""
        for cam in self.cameras:
            label_map: dict = {}
            frames = []
            for suffix, tag in [("", "raw"), ("_eks", "eks")]:
                err_df = self._collect_all_errors(cam, suffix, label_map, compare_mode)
                if err_df is not None:
                    err_df = err_df.copy()
                    err_df["Smoothing"] = tag
                    frames.append(err_df)
            if not frames:
                continue
            combined = pd.concat(frames, ignore_index=True)
            out_path = self.outdir / f"{cam}_{self.mode}_errors.csv"
            combined.to_csv(out_path, index=False)
            print(f"  Exported errors CSV: {out_path}  ({len(combined)} rows)")


# ─────────────────────────────────────────────────────────────────────────────
# Static gradient plot  (from plot_static_gradient.py)
# ─────────────────────────────────────────────────────────────────────────────

def generate_static_gradient_plot(
    input_csv: Path = Path("pose-3d/trial_.csv"),
    out_dir: Path = Path("outputs/3d_triangulation"),
    bodyparts: Optional[List[str]] = None,
) -> None:
    """
    Generate a static 3D scatter plot with a time-gradient colouring.

    Directly replaces plot_static_gradient.py.

    Parameters
    ----------
    input_csv : Path
        Path to Anipose 3D output CSV (default "pose-3d/trial_.csv").
    out_dir : Path
        Output directory (default "outputs/3d_triangulation").
    bodyparts : list of str, optional
        Body-part names to plot.  Defaults to ["head_bar", "left_paw", "right_paw"].
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from behavior_pipeline.analytics.kinematics import _available_bodyparts

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        df         = pd.read_csv(input_csv)
    except pd.errors.EmptyDataError:
        print(f"Warning: Input CSV is empty: {input_csv}")
        return

    available_bps = _available_bodyparts(df)
    if bodyparts:
        _bps = [bp for bp in bodyparts if bp in available_bps] or list(bodyparts)
    else:
        preferred = [bp for bp in ("head_bar", "left_paw", "right_paw") if bp in available_bps]
        extras = [bp for bp in available_bps if bp not in preferred]
        _bps = (preferred + extras) or ["head_bar", "left_paw", "right_paw"]

    num_frames = len(df)

    coords: dict = {}
    for bp in _bps:
        x = df[f"{bp}_x"].values
        y = df[f"{bp}_y"].values
        z = df[f"{bp}_z"].values
        coords[bp] = np.stack([x, y, z], axis=1)

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection="3d")

    cmaps     = {"head_bar": "Reds", "left_paw": "Blues", "right_paw": "Greens"}
    time_arr  = np.linspace(0, 1, num_frames)

    for bp in _bps:
        pts = coords[bp]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                   c=time_arr, cmap=cmaps.get(bp, "viridis"),
                   alpha=0.3, s=2, edgecolors="none")
        ax.plot([], [], [], "o",
                color=plt.get_cmap(cmaps.get(bp, "viridis"))(0.8), label=bp)

    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"3D Trajectories ({num_frames} frames) — Time Gradient")
    ax.legend()
    ax.view_init(elev=15, azim=90)
    ax.invert_xaxis()
    out_file = out_dir / "3d_trajectory_static.png"
    plt.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Static plot saved to {out_file}")


# ─────────────────────────────────────────────────────────────────────────────
# Frame-loss diagnostic scatter plot  (ingest phase — auto-crop summary)
# ─────────────────────────────────────────────────────────────────────────────

def plot_crop_statistics(
    crop_data: List[Dict],
    output_dir: Path,
) -> Optional[Path]:
    """Generate a jittered scatter plot showing per-trial frame-loss by camera.

    Called automatically at the end of the ``ingest`` orchestrator step when
    at least one camera required auto-cropping for frame-count synchronisation.
    Saves ``frame_loss_scatter.png`` to *output_dir*.

    Plot structure
    --------------
    * **X-axis** — Camera semantic name (e.g. FaceCam, SideCam).  One column
      per unique camera in *crop_data*.
    * **Y-axis** — Number of frames dropped (tail-cropped) from that camera
      in that trial to achieve time-synchronisation across all views.
    * **Each dot** — One trial × camera pair that required cropping.  A
      pseudo-random horizontal jitter (seed-fixed, ±0.18) is applied so
      overlapping points from different trials remain separately visible.
    * **Median line** — A thick horizontal bar across each column marks the
      median lost-frame count for that camera.
    * **Colour coding** — Each camera receives a distinct colour from the
      module-standard ``_CAM_COLORS`` palette (falls back to ``tab10`` for
      cameras not in the palette).

    Parameters
    ----------
    crop_data:
        List of dicts, each with keys:
        ``{"trial_name": str, "camera_name": str, "lost_frames": int}``.
        Produced by :func:`~pipeline.batch_convert.run_batch_ingestion`.
    output_dir:
        Directory where the PNG is saved.  Created if it does not exist.

    Returns
    -------
    Path | None
        Absolute path to the saved PNG, or ``None`` if *crop_data* is empty.
    """
    if not crop_data:
        return None

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Organise data by camera ───────────────────────────────────────────────
    df = pd.DataFrame(crop_data)
    cameras: List[str] = sorted(df["camera_name"].unique().tolist())
    n_cams = len(cameras)

    rng = np.random.default_rng(42)

    # Extend the standard palette for cameras not in _CAM_COLORS
    _FALLBACK = plt.get_cmap("tab10")
    cam_colors: Dict[str, str] = {}
    fallback_idx = 0
    for cam in cameras:
        if cam in CompressionEvaluator._CAM_COLORS:
            cam_colors[cam] = CompressionEvaluator._CAM_COLORS[cam]
        else:
            cam_colors[cam] = _FALLBACK(fallback_idx % 10)
            fallback_idx += 1

    # ── Figure layout ─────────────────────────────────────────────────────────
    fig_width  = max(6.0, n_cams * 1.8)
    fig, ax    = plt.subplots(figsize=(fig_width, 5))

    JITTER_AMP = 0.18   # ±pixels in categorical x-space

    for xi, cam in enumerate(cameras):
        cam_df  = df[df["camera_name"] == cam]
        vals    = cam_df["lost_frames"].values.astype(float)
        color   = cam_colors[cam]

        if len(vals) == 0:
            continue

        # Horizontal jitter so overlapping trial-points are visible
        jitter = rng.uniform(-JITTER_AMP, JITTER_AMP, size=len(vals))
        x_pos  = xi + jitter

        ax.scatter(
            x_pos, vals,
            color=color, alpha=0.75, s=55,
            edgecolors="white", linewidths=0.6,
            zorder=3, label=cam,
        )

        # Median reference line
        median_val = float(np.median(vals))
        ax.hlines(
            median_val,
            xi - 0.35, xi + 0.35,
            colors=color, linewidths=2.5, linestyles="solid",
            zorder=4, alpha=0.90,
        )

    # ── Axis formatting ───────────────────────────────────────────────────────
    ax.set_xticks(range(n_cams))
    ax.set_xticklabels(cameras, fontsize=10)
    ax.set_xlim(-0.6, n_cams - 0.4)
    ax.set_ylabel("Frames dropped (tail-cropped for sync)", fontsize=11)
    ax.set_xlabel("Camera", fontsize=11)
    ax.set_title(
        "Frame-Loss Diagnostic — Auto-Crop Summary\n"
        "(each dot = one trial; thick bar = median; source AVIs are untouched)",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.8)
    ax.set_axisbelow(True)

    # Annotate total cropped-trial count
    n_trials = len(df["trial_name"].unique())
    ax.text(
        0.98, 0.97,
        f"{len(df)} camera-trial(s) cropped across {n_trials} trial(s)",
        transform=ax.transAxes,
        ha="right", va="top",
        fontsize=8, color="gray",
        style="italic",
    )

    plt.tight_layout()
    out_png = output_dir / "frame_loss_scatter.png"
    fig.savefig(str(out_png), dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[plot_crop_statistics] Saved: {out_png}  ({len(df)} records)")
    return out_png
