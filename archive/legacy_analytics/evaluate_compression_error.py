#!/usr/bin/env python3
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import argparse
import subprocess
import io
from PIL import Image
from scipy.stats import gaussian_kde


def parse_lp_csv(csv_path):
    """Parse a DeepLabCut/LightningPose style multi-index CSV."""
    try:
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except FileNotFoundError:
        return None
    return df


def get_bodypart_coords(df, bodypart):
    """Extract x and y coordinates for a specific bodypart from a multi-index DataFrame."""
    cols = [c for c in df.columns if c[1] == bodypart]
    x_col = [c for c in cols if c[2] == 'x']
    y_col = [c for c in cols if c[2] == 'y']
    l_col = [c for c in cols if c[2] == 'likelihood']

    if not x_col or not y_col or not l_col:
        raise ValueError(f"Could not find x/y/likelihood columns for {bodypart}")

    return df[x_col[0]].values, df[y_col[0]].values, df[l_col[0]].values


def find_first_frame(analysis_roots_dict, cam):
    """Return the first RGB frame found for *cam* across any analysis root."""
    for root_name, root_path in analysis_roots_dict.items():
        root_dir = Path(root_path)
        if not root_dir.is_dir():
            continue
        for mp4 in sorted(root_dir.rglob(f"{cam}.mp4")):
            cmd = ["ffmpeg", "-y", "-i", str(mp4),
                   "-vframes", "1", "-f", "image2pipe", "-vcodec", "png", "pipe:1"]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode == 0 and result.stdout:
                img = Image.open(io.BytesIO(result.stdout)).convert("RGB")
                return np.array(img)
    return None


def raincloud_plot(ax, data, x_col, y_col, order, color="#4C9BE8"):
    """Raincloud: left half-violin (KDE) + right jittered strip with median bar."""
    rng = np.random.default_rng(42)

    VIO_W  = 0.38   # half-violin max half-width (left of centre)
    BOX_HW = 0.10   # IQR box half-width (centred)
    DOT_LO = 0.13   # jitter start (right of centre)
    DOT_HI = 0.42   # jitter end

    # palette matching reference image
    VIO_FILL   = "#A8C8E8"   # light blue fill
    VIO_EDGE   = "#5A9EC9"   # medium blue outline
    BOX_EDGE   = "#3A7CA5"   # box outline
    MED_COL    = "#1B4F72"   # median line
    DOT_COL    = "#5B9DC9"   # scatter dots

    for i, cat in enumerate(order):
        vals = data[data[x_col] == cat][y_col].dropna().values
        if len(vals) < 2:
            continue

        if np.std(vals) < 1e-6:
            # Constant (e.g. baseline = 0 error) — flat line spanning full width
            ax.hlines(vals[0], i - VIO_W, i + DOT_HI,
                      colors=MED_COL, lw=1.5, zorder=5, linestyles="dashed")
            continue

        # ── LEFT: KDE half-violin ─────────────────────────────────────────
        kde = gaussian_kde(vals, bw_method="scott")
        y_min, y_max = vals.min(), vals.max()
        pad = (y_max - y_min) * 0.05 + 0.1
        y_range = np.linspace(y_min - pad, y_max + pad, 300)
        density = kde(y_range)
        density = density / density.max() * VIO_W

        ax.fill_betweenx(y_range, i - density, i,
                         alpha=0.70, color=VIO_FILL, linewidth=0)
        ax.plot(i - density, y_range, color=VIO_EDGE, lw=0.9)
        ax.vlines(i, y_range[0], y_range[-1], colors=VIO_EDGE, lw=0.6,
                  alpha=0.5)   # right edge of half-violin

        # ── CENTRE: box plot (IQR box + whiskers + median) ───────────────
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        iqr = q75 - q25
        wlo = max(vals.min(), q25 - 1.5 * iqr)
        whi = min(vals.max(), q75 + 1.5 * iqr)

        from matplotlib.patches import FancyBboxPatch
        box = plt.Rectangle(
            (i - BOX_HW, q25), 2 * BOX_HW, iqr,
            linewidth=1.3, edgecolor=BOX_EDGE, facecolor="white", zorder=4,
        )
        ax.add_patch(box)
        ax.hlines(med, i - BOX_HW, i + BOX_HW,
                  colors=MED_COL, lw=2.2, zorder=5)
        # whisker lines
        ax.vlines(i, wlo, q25, colors=BOX_EDGE, lw=1.0, zorder=3)
        ax.vlines(i, q75, whi, colors=BOX_EDGE, lw=1.0, zorder=3)
        cap_hw = BOX_HW * 0.5
        ax.hlines([wlo, whi], i - cap_hw, i + cap_hw,
                  colors=BOX_EDGE, lw=1.0, zorder=3)

        # ── RIGHT: jittered strip ─────────────────────────────────────────
        jitter = rng.uniform(DOT_LO, DOT_HI, size=len(vals))
        ax.scatter(i + jitter, vals,
                   alpha=0.35, s=7, color=DOT_COL, zorder=3, linewidths=0)

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=20, ha="right", fontsize=8)
    ax.set_xlim(-0.6, len(order) - 0.5)

def _collect_errors(cam, qualities, baseline, bodyparts, suffix, mode):
    """Return a concat'd error DataFrame for one camera + smoothing type."""
    mv_cam_map = {
        "FaceCam": "default_Face", "FrontCam": "default_Front",
        "SideCam": "default_Side", "MirrorSideCam": "default_Mirror",
    }

    def csv_path(q, suf):
        if mode == "multiview":
            mc = mv_cam_map.get(cam, cam)
            return Path(f"projects/multiview/LP_Multiview_{q}/outputs/video_preds/{mc}{suf}.csv")
        return Path(f"projects/LP_{cam}_{q}/outputs/video_preds/{cam}{suf}.csv")

    df_base = parse_lp_csv(csv_path(baseline, suffix))
    if df_base is None:
        return None

    all_errors = []
    num_frames = len(df_base)

    # Baseline = 0 error by definition
    for bp in bodyparts:
        all_errors.append(pd.DataFrame({
            "Quality": baseline, "BodyPart": bp,
            "Error": np.zeros(num_frames),
        }))

    for q in qualities:
        df_q = parse_lp_csv(csv_path(q, suffix))
        if df_q is None:
            print(f"  Warning: CSV missing for {cam} {q}")
            continue

        min_len = min(len(df_q), len(df_base))
        if len(df_q) != len(df_base):
            print(f"  Warning: frame count mismatch {cam} {q} ({len(df_q)} vs {len(df_base)})")
        db = df_base.iloc[:min_len]
        dq = df_q.iloc[:min_len]

        for bp in bodyparts:
            try:
                xb, yb, lb = get_bodypart_coords(db, bp)
                xq, yq, lq = get_bodypart_coords(dq, bp)
            except ValueError as e:
                print(f"  Warning: {e}")
                continue
            mask = (lb > 0.6) & (lq > 0.6)
            err = np.sqrt((xb[mask] - xq[mask])**2 + (yb[mask] - yq[mask])**2)
            all_errors.append(pd.DataFrame({
                "Quality": q, "BodyPart": bp, "Error": err,
            }))

    return pd.concat(all_errors, ignore_index=True) if all_errors else None


def plot_summary(cameras, qualities, baseline, bodyparts, plot_labels,
                 outdir, mode):
    """
    Single summary figure: mean ± SEM point plot.
    Rows = body parts.  Cols = [raw] | [smoothed (EKS)].
    Camera = colour.  Quality = x-axis.  All cameras overlaid.
    """
    COLORS = {
        "FaceCam":       "#E74C3C",   # red
        "FrontCam":      "#2980B9",   # blue
        "SideCam":       "#27AE60",   # green
        "MirrorSideCam": "#F39C12",   # orange
    }
    MARKERS = {
        "FaceCam": "o", "FrontCam": "s",
        "SideCam": "^", "MirrorSideCam": "D",
    }

    smoothings = [("raw", ""), ("smoothed (EKS)", "_eks")]
    nrows = len(bodyparts)
    ncols = 2

    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(14, 4 * nrows + 1),
        sharey="row",
    )
    if nrows == 1:
        axes = [axes]

    for col_idx, (sname, suffix) in enumerate(smoothings):
        for row_idx, bp in enumerate(bodyparts):
            ax = axes[row_idx][col_idx]

            for cam in cameras:
                err_df = _collect_errors(cam, qualities, baseline,
                                         bodyparts, suffix=suffix, mode=mode)
                if err_df is None:
                    continue

                bp_df = err_df[err_df["BodyPart"] == bp]
                if bp_df.empty:
                    continue

                means, sems, xs = [], [], []
                for xi, q in enumerate(plot_labels):
                    vals = bp_df[bp_df["Quality"] == q]["Error"].dropna().values
                    if len(vals) == 0:
                        continue
                    means.append(vals.mean())
                    sems.append(vals.std(ddof=1) / np.sqrt(len(vals))
                                if len(vals) > 1 else 0.0)
                    xs.append(xi)

                if not xs:
                    continue

                c = COLORS.get(cam, "gray")
                m = MARKERS.get(cam, "o")
                ax.errorbar(
                    xs, means, yerr=sems,
                    color=c, marker=m, markersize=6,
                    linewidth=1.6, capsize=3, capthick=1.2,
                    label=cam, zorder=3,
                )

            ax.set_title(f"{bp}  —  {sname}", fontsize=9)
            ax.set_xticks(range(len(plot_labels)))
            ax.set_xticklabels(plot_labels, rotation=20, ha="right", fontsize=8)
            ax.set_xlim(-0.5, len(plot_labels) - 0.5)
            ax.set_ylabel("Mean pixel error ± SEM (px)", fontsize=8)
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            ax.axvline(0.5, color="gray", lw=0.8, linestyle=":", alpha=0.6)

            if row_idx == 0 and col_idx == ncols - 1:
                ax.legend(loc="upper right", fontsize=8, framealpha=0.85)

    axes[0][0].set_title(f"raw  —  {axes[0][0].get_title().split('—')[-1].strip()}"
                         if "—" in axes[0][0].get_title()
                         else axes[0][0].get_title())

    fig.suptitle(
        f"Summary — mean compression error across cameras  ({mode})",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    out_path = Path(outdir) / f"summary_{mode}_error_plot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved summary: {out_path}")


def plot_model_comparison(cameras, qualities, baseline, bodyparts, plot_labels,
                          outdir, mode):
    """
    Same axes as camera-comparison (x=quality, y=pixel error).
    Each quality/model gets ONE colour shared by ALL cameras.
    Individual cameras are distinguished by marker shape, offset slightly on x.
    A thicker mean-across-cameras marker is drawn on top.
    Rows = body parts.  Cols = [raw] | [smoothed (EKS)].
    """
    cmap = plt.get_cmap("tab10")
    # quality → colour  (same quality = same colour regardless of camera)
    model_colors  = {q: cmap(i) for i, q in enumerate(plot_labels)}

    # camera → marker shape (shape distinguishes cameras within a quality)
    cam_markers = dict(zip(cameras, ["o", "s", "^", "D"]))
    # small x-offsets so 4 cameras don't overlap at the same x tick
    n_cam = len(cameras)
    offsets = np.linspace(-0.25, 0.25, n_cam)

    smoothings = [("raw", ""), ("smoothed (EKS)", "_eks")]
    nrows = len(bodyparts)

    # Pre-collect: all_stats[sname][cam][q][bp] = (mean, sem)
    print("  Collecting data for model comparison…")
    all_stats = {}
    for sname, suffix in smoothings:
        all_stats[sname] = {}
        for cam in cameras:
            err_df = _collect_errors(cam, qualities, baseline, bodyparts,
                                     suffix=suffix, mode=mode)
            cam_stats = {}
            if err_df is not None:
                for q in plot_labels:
                    q_stats = {}
                    qdf = err_df[err_df["Quality"] == q]
                    for bp in bodyparts:
                        vals = qdf[qdf["BodyPart"] == bp]["Error"].dropna().values
                        if len(vals):
                            q_stats[bp] = (
                                vals.mean(),
                                vals.std(ddof=1) / np.sqrt(len(vals))
                                if len(vals) > 1 else 0.0,
                            )
                    cam_stats[q] = q_stats
            all_stats[sname][cam] = cam_stats

    fig, axes = plt.subplots(
        nrows=nrows, ncols=2,
        figsize=(14, 4 * nrows + 1),
        sharey="row",
    )
    if nrows == 1:
        axes = [axes]

    for col_idx, (sname, _) in enumerate(smoothings):
        for row_idx, bp in enumerate(bodyparts):
            ax = axes[row_idx][col_idx]
            legend_handles = {}

            for qi, q in enumerate(plot_labels):
                c = model_colors[q]

                # ── individual camera dots (offset, small, same quality colour) ──
                for ci, cam in enumerate(cameras):
                    entry = all_stats[sname].get(cam, {}).get(q, {}).get(bp)
                    if entry is None:
                        continue
                    xpos = qi + offsets[ci]
                    ax.errorbar(
                        xpos, entry[0], yerr=entry[1],
                        color=c, marker=cam_markers[cam],
                        markersize=6, markeredgewidth=0.6,
                        markerfacecolor=c, markeredgecolor="white",
                        linewidth=0, capsize=2, capthick=1,
                        alpha=0.75, zorder=3,
                    )

                # ── cross-camera mean (larger filled diamond, same colour) ──
                cam_means = [
                    all_stats[sname].get(cam, {}).get(q, {}).get(bp, (None,))[0]
                    for cam in cameras
                ]
                cam_means = [v for v in cam_means if v is not None]
                if cam_means:
                    grand_mean = np.mean(cam_means)
                    grand_sem  = np.std(cam_means, ddof=1) / np.sqrt(len(cam_means)) \
                                 if len(cam_means) > 1 else 0.0
                    h = ax.errorbar(
                        qi, grand_mean, yerr=grand_sem,
                        color=c, marker="D",
                        markersize=9, markeredgewidth=1.2,
                        markerfacecolor=c, markeredgecolor="white",
                        linewidth=0, capsize=3, capthick=1.3,
                        zorder=5, label=q,
                    )
                    legend_handles[q] = h

            # connect grand-means across qualities with a thin line per quality
            for qi, q in enumerate(plot_labels):
                pass   # lines would cross-cut; skip — dots are clearest here

            ax.set_xticks(range(len(plot_labels)))
            ax.set_xticklabels(plot_labels, rotation=20, ha="right", fontsize=8)
            ax.set_xlim(-0.6, len(plot_labels) - 0.5)
            ax.set_title(f"{bp}  —  {sname}", fontsize=9)
            ax.set_ylabel("Mean pixel error ± SEM (px)", fontsize=8)
            ax.grid(axis="y", linestyle="--", alpha=0.5)

            # camera marker legend (shapes)  — draw once in first panel
            if col_idx == 0 and row_idx == 0:
                for cam in cameras:
                    ax.scatter([], [], marker=cam_markers[cam], color="gray",
                               s=40, label=f"  {cam}", zorder=0)
                ax.legend(loc="upper left", fontsize=7, framealpha=0.85,
                          title="Camera (shape)", title_fontsize=7)

            if row_idx == 0 and col_idx == 1 and legend_handles:
                from matplotlib.lines import Line2D
                handles = [
                    Line2D([0], [0], marker="D", color="w",
                           markerfacecolor=model_colors[q], markersize=8,
                           label=q, markeredgecolor="white")
                    for q in plot_labels if q in legend_handles
                ]
                ax.legend(handles=handles, loc="upper right", fontsize=7,
                          framealpha=0.85, title="Model (colour)", title_fontsize=7)

    fig.suptitle(
        f"Model comparison  (colour=quality, shape=camera)  —  {mode}",
        fontsize=12, y=1.01,
    )
    plt.tight_layout()
    out_path = Path(outdir) / f"model_comparison_{mode}_error_plot.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate compression artifacts by comparing to baseline.")
    parser.add_argument("--config",              type=str, default="config.yml")
    parser.add_argument("--baseline",            type=str, default="test_raw")
    parser.add_argument("--outdir",              type=str, default="outputs/evaluation")
    parser.add_argument("--mode",                type=str,
                        choices=["singleview", "multiview"], default="singleview")
    parser.add_argument("--summary-only",        action="store_true",
                        help="(alias) same as --camera-comparison")
    parser.add_argument("--camera-comparison",   action="store_true",
                        help="Only plot: camera=colour, x=quality")
    parser.add_argument("--model-comparison",    action="store_true",
                        help="Only plot: model/quality=colour, x=camera")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cameras         = ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"]
    analysis_roots  = cfg.get("paths", {}).get("analysis_roots", {})
    all_root_keys   = list(analysis_roots.keys())
    bodyparts       = cfg.get("annotation", {}).get("bodyparts", [])

    if args.baseline not in all_root_keys:
        print(f"Error: baseline '{args.baseline}' not in analysis_roots.")
        return

    qualities   = [q for q in all_root_keys if q != args.baseline]
    plot_labels = [args.baseline] + qualities

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # ── summary flags: skip per-camera plots ─────────────────────────────
    do_cam_cmp   = args.summary_only or args.camera_comparison
    do_model_cmp = args.model_comparison

    if do_cam_cmp or do_model_cmp:
        if do_cam_cmp:
            print(f"\n── Camera comparison ({args.mode}) ──────────────────────")
            plot_summary(cameras, qualities, args.baseline, bodyparts,
                         plot_labels, outdir, args.mode)
        if do_model_cmp:
            print(f"\n── Model comparison ({args.mode}) ───────────────────────")
            plot_model_comparison(cameras, qualities, args.baseline, bodyparts,
                                  plot_labels, outdir, args.mode)
        return

    for cam in cameras:
        print(f"\n── {cam} ──────────────────────────────────────────")

        # ── collect error data for both smoothing types ───────────────────
        error_raw      = _collect_errors(cam, qualities, args.baseline,
                                         bodyparts, suffix="",     mode=args.mode)
        error_smoothed = _collect_errors(cam, qualities, args.baseline,
                                         bodyparts, suffix="_eks", mode=args.mode)

        if error_raw is None and error_smoothed is None:
            print(f"  No data for {cam} — skipping.")
            continue

        # ── first frame of source video ───────────────────────────────────
        frame_img = find_first_frame(analysis_roots, cam)

        # ── build figure: N_bodyparts rows × 3 cols ──────────────────────
        #   col 0 (width 2): raw raincloud
        #   col 1 (width 1): camera frame  ← middle column
        #   col 2 (width 2): smoothed raincloud
        nrows = len(bodyparts)
        fig = plt.figure(figsize=(20, 4 * nrows + 1))
        gs  = gridspec.GridSpec(
            nrows, 3,
            width_ratios=[2, 1.8, 2],
            figure=fig,
            hspace=0.45, wspace=0.35,
        )

        axes_raw    = [fig.add_subplot(gs[i, 0]) for i in range(nrows)]
        ax_frame    =  fig.add_subplot(gs[:, 1])   # spans ALL bodypart rows
        axes_smooth = [fig.add_subplot(gs[i, 2]) for i in range(nrows)]

        # ── middle column: camera still ───────────────────────────────────
        if frame_img is not None:
            ax_frame.imshow(frame_img)
        else:
            ax_frame.text(0.5, 0.5, f"{cam}\n(no frame found)",
                          ha="center", va="center",
                          transform=ax_frame.transAxes, fontsize=10)
        ax_frame.set_title(f"{cam}\nsource frame", fontsize=9, pad=4)
        ax_frame.axis("off")

        # ── left/right columns: raincloud plots ───────────────────────────
        for axes, err_df, sname in [
            (axes_raw,    error_raw,      "raw"),
            (axes_smooth, error_smoothed, "smoothed (EKS)"),
        ]:
            for i, bp in enumerate(bodyparts):
                ax = axes[i]
                if err_df is not None:
                    bp_df = err_df[err_df["BodyPart"] == bp]
                    raincloud_plot(ax, bp_df, "Quality", "Error", plot_labels)
                else:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes, fontsize=9)

                ax.set_title(f"{bp}  [{sname}]", fontsize=8, pad=3)
                ax.set_ylabel("Pixel error (px)", fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.5)
                if i < nrows - 1:
                    ax.set_xlabel("")
                else:
                    ax.set_xlabel("Compression setting", fontsize=8)

        fig.suptitle(
            f"{cam} — Compression Error  ({args.mode})",
            fontsize=12, y=1.01,
        )
        out_path = outdir / f"{cam}_{args.mode}_error_plot.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
