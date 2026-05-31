import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)

def plot_and_animate():
    input_csv = Path("pose-3d/trial_.csv")
    out_dir = Path("outputs/3d_triangulation")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    df = pd.read_csv(input_csv)
    df = df.ffill().bfill()
    num_frames = len(df)
    bps = ['head_bar', 'left_paw', 'right_paw']
    
    # Extract coordinates
    coords = {}
    for bp in bps:
        x = df[f"{bp}_x"].values
        y = df[f"{bp}_y"].values
        z = df[f"{bp}_z"].values
        coords[bp] = np.stack([x, y, z], axis=1) # shape (N, 3)
        
    # --- STATIC PLOT WITH GRADIENT & TRANSPARENCY ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    cmaps = {'head_bar': 'Reds', 'left_paw': 'Blues', 'right_paw': 'Greens'}
    colors = {'head_bar': 'red', 'left_paw': 'blue', 'right_paw': 'green'}
    time_arr = np.linspace(0, 1, num_frames)
    
    for bp in bps:
        pts = coords[bp]
        # Scatter with gradient and transparency
        ax.scatter(pts[:,0], pts[:,1], pts[:,2], 
                   c=time_arr, cmap=cmaps[bp], alpha=0.3, s=2, edgecolors='none')
        # Dummy plot for legend
        ax.plot([], [], [], 'o', color=plt.get_cmap(cmaps[bp])(0.8), label=bp)
        
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"3D Trajectories ({num_frames} frames) - FaceCam View")
    ax.legend()
    
    # Set view angle: looking from +Y (FaceCam) towards -Y.
    ax.view_init(elev=15, azim=90)
    ax.invert_xaxis()
    
    plt.savefig(out_dir / "3d_trajectory_static.png", dpi=300)
    plt.close(fig)
    
    # --- ANIMATION ---
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Compute limits
    all_x = np.concatenate([coords[bp][:,0] for bp in bps])
    all_y = np.concatenate([coords[bp][:,1] for bp in bps])
    all_z = np.concatenate([coords[bp][:,2] for bp in bps])
    
    all_x = all_x[~np.isnan(all_x)]
    all_y = all_y[~np.isnan(all_y)]
    all_z = all_z[~np.isnan(all_z)]
    
    margin = 10
    ax.set_xlim(np.min(all_x)-margin, np.max(all_x)+margin)
    ax.set_ylim(np.min(all_y)-margin, np.max(all_y)+margin)
    ax.set_zlim(np.min(all_z)-margin, np.max(all_z)+margin)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    
    # Set view angle for animation
    ax.view_init(elev=15, azim=90)
    ax.invert_xaxis()
    
    # Initialize scatter points and lines
    scatters = {bp: ax.plot([], [], [], 'o', color=colors[bp], label=bp)[0] for bp in bps}
    lines = [
        ax.plot([], [], [], '-', color='gray', alpha=0.8)[0], # head to left
        ax.plot([], [], [], '-', color='gray', alpha=0.8)[0]  # head to right
    ]
    
    # Trails for hands (1 second = 230 frames)
    trail_len = 230
    trails = {
        'left_paw': ax.plot([], [], [], '-', color='blue', alpha=0.4, linewidth=2)[0],
        'right_paw': ax.plot([], [], [], '-', color='green', alpha=0.4, linewidth=2)[0]
    }
    
    ax.legend()
    
    def update(frame_idx):
        if frame_idx % 1000 == 0:
            logging.info(f"Rendering frame {frame_idx}/{num_frames}")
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
        
        ax.set_title(f"Frame {frame_idx}")
        return list(scatters.values()) + lines + list(trails.values())
        
    ani = animation.FuncAnimation(fig, update, frames=num_frames, blit=False)
    
    out_vid = out_dir / "3d_trajectory.mp4"
    logging.info(f"Saving video to {out_vid}...")
    
    extra_args = [
        '-vcodec', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '15',
        '-g', '30'
    ]
    
    ani.save(str(out_vid), writer='ffmpeg', fps=230, extra_args=extra_args)
    logging.info("Done.")

if __name__ == "__main__":
    plot_and_animate()
