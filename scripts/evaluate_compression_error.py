#!/usr/bin/env python3
import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse

def parse_lp_csv(csv_path):
    """Parse a DeepLabCut/LightningPose style multi-index CSV."""
    try:
        df = pd.read_csv(csv_path, header=[0, 1, 2], index_col=0)
    except FileNotFoundError:
        return None
    return df

def get_bodypart_coords(df, bodypart):
    """Extract x and y coordinates for a specific bodypart from a multi-index DataFrame."""
    # Find columns for this bodypart
    cols = [c for c in df.columns if c[1] == bodypart]
    x_col = [c for c in cols if c[2] == 'x']
    y_col = [c for c in cols if c[2] == 'y']
    l_col = [c for c in cols if c[2] == 'likelihood']
    
    if not x_col or not y_col or not l_col:
        raise ValueError(f"Could not find x/y/likelihood columns for {bodypart}")
        
    return df[x_col[0]].values, df[y_col[0]].values, df[l_col[0]].values

def main():
    parser = argparse.ArgumentParser(description="Evaluate compression artifacts by comparing to baseline.")
    parser.add_argument("--config", type=str, default="config.yml", help="Path to config.yml")
    parser.add_argument("--baseline", type=str, default="test_raw", help="Name of the baseline quality set")
    parser.add_argument("--outdir", type=str, default="outputs/evaluation", help="Output directory for plots")
    parser.add_argument("--mode", type=str, choices=["singleview", "multiview"], default="singleview", help="Evaluation mode")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    cameras = ["FaceCam", "FrontCam", "SideCam", "MirrorSideCam"]
    analysis_roots = list(cfg.get("paths", {}).get("analysis_roots", {}).keys())
    bodyparts = cfg.get("annotation", {}).get("bodyparts", [])

    if args.baseline not in analysis_roots:
        print(f"Error: Baseline '{args.baseline}' not found in config's analysis_roots.")
        return

    # Remove baseline from the comparison list, ordered as in config
    qualities = [q for q in analysis_roots if q != args.baseline]
    # To plot, the x-axis will be: [Baseline, q1, q2, ...]
    plot_labels = [args.baseline] + qualities

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    smoothing_types = [
        {"name": "raw", "suffix": ""},
        {"name": "smoothed", "suffix": "_eks"}
    ]

    for smoothing in smoothing_types:
        suffix = smoothing["suffix"]
        
        for cam in cameras:
            # We will collect a dataframe of errors for this camera and smoothing type
            # Columns: 'Quality', 'BodyPart', 'Error'
            all_errors = []

            # 1. Load baseline data
            if args.mode == "multiview":
                cam_map = {"FaceCam": "default_Face", "FrontCam": "default_Front", "SideCam": "default_Side", "MirrorSideCam": "default_Mirror"}
                mv_cam = cam_map.get(cam, cam)
                baseline_csv = Path(f"projects/multiview/LP_Multiview_{args.baseline}/outputs/video_preds/{mv_cam}{suffix}.csv")
            else:
                baseline_csv = Path(f"projects/LP_{cam}_{args.baseline}/outputs/video_preds/{cam}{suffix}.csv")
            df_base = parse_lp_csv(baseline_csv)
            if df_base is None:
                print(f"Warning: Baseline data not found for {cam} ({smoothing['name']}). Please run the 'predict' (and 'eks') step first.")
                continue

            # We insert baseline with 0 errors just for plotting
            num_frames = len(df_base)
            for bp in bodyparts:
                df_temp = pd.DataFrame({
                    "Quality": args.baseline,
                    "BodyPart": bp,
                    "Error": np.zeros(num_frames)
                })
                all_errors.append(df_temp)

            # 2. Iterate through qualities and compute Euclidean pixel error
            for q in qualities:
                if args.mode == "multiview":
                    cam_map = {"FaceCam": "default_Face", "FrontCam": "default_Front", "SideCam": "default_Side", "MirrorSideCam": "default_Mirror"}
                    mv_cam = cam_map.get(cam, cam)
                    q_csv = Path(f"projects/multiview/LP_Multiview_{q}/outputs/video_preds/{mv_cam}{suffix}.csv")
                else:
                    q_csv = Path(f"projects/LP_{cam}_{q}/outputs/video_preds/{cam}{suffix}.csv")
                df_q = parse_lp_csv(q_csv)
                if df_q is None:
                    print(f"Warning: Data not found for {cam} {q} ({smoothing['name']}).")
                    continue
                
                # Check frame counts
                if len(df_q) != len(df_base):
                    print(f"Warning: Frame count mismatch for {cam} {q} ({len(df_q)} vs {len(df_base)}).")
                    # truncate to min length
                    min_len = min(len(df_q), len(df_base))
                    df_q = df_q.iloc[:min_len]
                    df_base_aligned = df_base.iloc[:min_len]
                else:
                    df_base_aligned = df_base

                for bp in bodyparts:
                    try:
                        x_base, y_base, l_base = get_bodypart_coords(df_base_aligned, bp)
                        x_q, y_q, l_q = get_bodypart_coords(df_q, bp)
                    except ValueError as e:
                        print(f"Error parsing bodypart {bp} for {cam} {q}: {e}")
                        continue
                    
                    valid_mask = (l_base > 0.6) & (l_q > 0.6)
                    error = np.sqrt((x_base[valid_mask] - x_q[valid_mask])**2 + (y_base[valid_mask] - y_q[valid_mask])**2)
                    
                    df_temp = pd.DataFrame({
                        "Quality": q,
                        "BodyPart": bp,
                        "Error": error
                    })
                    all_errors.append(df_temp)

            if not all_errors:
                continue
                
            error_df = pd.concat(all_errors, ignore_index=True)

            # 3. Generate Plot
            # 3 subplots vertically, one for each body part
            fig, axes = plt.subplots(nrows=len(bodyparts), ncols=1, figsize=(10, 4 * len(bodyparts)), sharex=True)
            if len(bodyparts) == 1:
                axes = [axes]
                
            for i, bp in enumerate(bodyparts):
                bp_df = error_df[error_df["BodyPart"] == bp]
                
                # Violinplot shows the probability density of the data
                sns.violinplot(
                    data=bp_df, 
                    x="Quality", 
                    y="Error", 
                    ax=axes[i], 
                    order=plot_labels,
                    inner="quartile", # Show quartiles inside the violin
                    color="skyblue"
                )
                
                axes[i].set_title(f"{cam} - {bp} Pixel Error ({smoothing['name']})")
                axes[i].set_ylabel("Pixel Error (Euclidean Distance)")
                axes[i].grid(axis='y', linestyle='--', alpha=0.7)

            axes[-1].set_xlabel("Video Quality / Compression Setting")
            
            plt.tight_layout()
            out_path = outdir / f"{cam}_{smoothing['name']}_{args.mode}_error_plot.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            
            print(f"Saved plot: {out_path}")

if __name__ == "__main__":
    main()
