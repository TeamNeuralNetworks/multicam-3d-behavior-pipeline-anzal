import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path

def generate_static_plot():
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
        coords[bp] = np.stack([x, y, z], axis=1)
        
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Colormaps: Head->Reds, Left->Blues, Right->Greens
    cmaps = {'head_bar': 'Reds', 'left_paw': 'Blues', 'right_paw': 'Greens'}
    time_arr = np.linspace(0, 1, num_frames)
    
    for bp in bps:
        pts = coords[bp]
        # Scatter with gradient (c=time_arr maps to the colormap)
        ax.scatter(pts[:,0], pts[:,1], pts[:,2], 
                   c=time_arr, cmap=cmaps[bp], alpha=0.3, s=2, edgecolors='none')
        # Dummy plot for legend
        ax.plot([], [], [], 'o', color=plt.get_cmap(cmaps[bp])(0.8), label=bp)
        
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("Z (mm)")
    ax.set_title(f"3D Trajectories ({num_frames} frames) - FaceCam View (Time Gradient)")
    ax.legend()
    
    # Set view angle
    ax.view_init(elev=15, azim=90)
    ax.invert_xaxis()
    
    out_file = out_dir / "3d_trajectory_static.png"
    plt.savefig(out_file, dpi=300)
    print(f"Static plot saved to {out_file}")

if __name__ == "__main__":
    generate_static_plot()
