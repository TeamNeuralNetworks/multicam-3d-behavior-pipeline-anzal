# Infrastructure and Hardware Arbitration

The Behavior Pipeline Multicam is designed to seamlessly scale across single-node workstations and High Performance Computing (HPC) environments.

## Local vs. HPC Split

The computational demands of multi-camera tracking dictate a strict bifurcation of tasks:
1. **Local Workstations:** Required for any task necessitating a Graphical User Interface (GUI), such as frame extraction (`behavior-pipeline dlc-setup`) and manual point annotation (`behavior-pipeline dlc-label`).
2. **HPC Clusters:** Ideal for computationally expensive, headless tasks, specifically Lightning Pose network training and inference (`behavior-pipeline train`).

The pipeline uses `pipeline_state.json` coupled with `fasteners.InterProcessLock` to maintain an atomic tracking ledger. This allows users to pack up their working directory, transfer it via `scp` or `rsync` to an HPC node, and resume seamlessly without corrupting state.

## Headless DeepLabCut Calls (X11 Constraints)

Executing GUI commands on headless HPC login nodes will result in fatal X11 display server errors. The pipeline explicitly isolates GUI-dependent DLC commands (`dlc-setup` and `dlc-label`). When migrating to an HPC for Phase 3, the pipeline interacts with DeepLabCut and Lightning Pose in a strictly headless manner, interacting directly with configuration files and bypassing any `matplotlib` or `wxPython` GUI instantiations.

## Dynamic Configuration Manager & Hardware Arbitration

To maximize resource utilization while preventing crashes, the pipeline's dynamic configuration manager automatically arbitrates hardware limits:

- **CPU Scaling for FFmpeg:** During the ingestion phase (`batch_convert.py`), the `ThreadPoolExecutor` dynamically scales parallel `.avi` to `.mp4` transcoding tasks based on the number of available CPU cores.
- **NVDEC Decoder Fallbacks:** Certain formats (like `yuvj420p` MJPEG streams) can saturate or crash the NVIDIA hardware decoder (NVDEC). The pipeline actively detects these streams and forces a robust software-decoding fallback path within FFmpeg before passing the stream back to the GPU for H.264 encoding.
- **GPU VRAM Allocation:** Lightning Pose consumes significant Video RAM, especially during multi-view batch processing. The pipeline checks available PyTorch CUDA properties and dynamically adjusts the `batch_size` parameter in the scaffolded `config.yaml` to prevent Out-Of-Memory (OOM) errors on constrained GPU hardware.
