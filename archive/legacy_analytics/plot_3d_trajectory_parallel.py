import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import multiprocessing as mp
import subprocess
import shutil

def render_chunk(args):
    start_frame, end_frame, coords, bps, num_frames, trail_len, colors, limits, out_dir = args
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    margin = 10
    ax.set_xlim(limits['x'][0]-margin, limits['x'][1]+margin)
    ax.set_ylim(limits['y'][0]-margin, limits['y'][1]+margin)
    ax.set_zlim(limits['z'][0]-margin, limits['z'][1]+margin)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    
    ax.view_init(elev=15, azim=90)
    ax.invert_xaxis()
    
    # Initialize scatter points and lines
    scatters = {bp: ax.plot([], [], [], 'o', color=colors[bp], label=bp)[0] for bp in bps}
    lines = [
        ax.plot([], [], [], '-', color='gray', alpha=0.8)[0], # head to left
        ax.plot([], [], [], '-', color='gray', alpha=0.8)[0]  # head to right
    ]
    
    # Trails
    trails = {
        'left_paw': ax.plot([], [], [], '-', color=colors['left_paw'], alpha=0.4, linewidth=2)[0],
        'right_paw': ax.plot([], [], [], '-', color=colors['right_paw'], alpha=0.4, linewidth=2)[0]
    }
    
    for frame_idx in range(start_frame, end_frame):
        ax.set_title(f"Frame {frame_idx}")
        
        # Update scatters
        for bp in bps:
            pt = coords[bp][frame_idx]
            scatters[bp].set_data(np.array([pt[0]]), np.array([pt[1]]))
            scatters[bp].set_3d_properties(np.array([pt[2]]))
            
        h = coords['head_bar'][frame_idx]
        l = coords['left_paw'][frame_idx]
        r = coords['right_paw'][frame_idx]
        
        lines[0].set_data(np.array([h[0], l[0]]), np.array([h[1], l[1]]))
        lines[0].set_3d_properties(np.array([h[2], l[2]]))
        
        lines[1].set_data(np.array([h[0], r[0]]), np.array([h[1], r[1]]))
        lines[1].set_3d_properties(np.array([h[2], r[2]]))
        
        # Update trails
        start_idx = max(0, frame_idx - trail_len)
        for bp in ['left_paw', 'right_paw']:
            trail_pts = coords[bp][start_idx:frame_idx+1]
            trails[bp].set_data(trail_pts[:,0], trail_pts[:,1])
            trails[bp].set_3d_properties(trail_pts[:,2])
            
        out_file = out_dir / f"frame_{frame_idx:05d}.png"
        fig.savefig(out_file, dpi=100)
        
    plt.close(fig)
    return end_frame - start_frame

def plot_parallel():
    input_csv = Path("pose-3d/trial_.csv")
    out_dir = Path("outputs/3d_triangulation")
    frames_dir = out_dir / "frames"
    
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    df = pd.read_csv(input_csv).ffill().bfill()
    num_frames = len(df)
    bps = ['head_bar', 'left_paw', 'right_paw']
    
    coords = {}
    for bp in bps:
        x = df[f"{bp}_x"].values
        y = df[f"{bp}_y"].values
        z = df[f"{bp}_z"].values
        coords[bp] = np.stack([x, y, z], axis=1)
        
    all_x = np.concatenate([coords[bp][:,0] for bp in bps])
    all_y = np.concatenate([coords[bp][:,1] for bp in bps])
    all_z = np.concatenate([coords[bp][:,2] for bp in bps])
    all_x, all_y, all_z = all_x[~np.isnan(all_x)], all_y[~np.isnan(all_y)], all_z[~np.isnan(all_z)]
    
    limits = {
        'x': (np.min(all_x), np.max(all_x)),
        'y': (np.min(all_y), np.max(all_y)),
        'z': (np.min(all_z), np.max(all_z))
    }
    
    colors = {'head_bar': 'red', 'left_paw': 'blue', 'right_paw': 'green'}
    trail_len = 50  # Reduced to 50
    
    num_cores = max(1, mp.cpu_count() - 2)
    chunk_size = int(np.ceil(num_frames / num_cores))
    
    args_list = []
    for i in range(0, num_frames, chunk_size):
        end_idx = min(i + chunk_size, num_frames)
        args_list.append((i, end_idx, coords, bps, num_frames, trail_len, colors, limits, frames_dir))
    
    print(f"Rendering {num_frames} frames using {num_cores} cores ({len(args_list)} chunks of ~{chunk_size} frames)...")
    
    pool = mp.Pool(processes=num_cores)
    
    completed_frames = 0
    for chunk_frames in pool.imap_unordered(render_chunk, args_list):
        completed_frames += chunk_frames
        print(f"Rendered {completed_frames}/{num_frames} frames")
            
    pool.close()
    pool.join()
    
    print("Stitching frames with ffmpeg...")
    out_vid = out_dir / "3d_trajectory.mp4"
    if out_vid.exists():
        out_vid.unlink()
        
    cmd = [
        "ffmpeg", "-y", "-framerate", "230", "-i", str(frames_dir / "frame_%05d.png"),
        "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "15", "-g", "30", str(out_vid)
    ]
    subprocess.run(cmd, check=True)
    
    print("Done! Cleaning up frames...")
    shutil.rmtree(frames_dir)

if __name__ == "__main__":
    plot_parallel()
