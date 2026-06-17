import sys

def rewrite_orchestrator():
    in_file = "src/behavior_pipeline/pipeline/orchestrator.py"
    with open(in_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out_lines = lines[:1194]

    out_lines.extend([
        '    # ── interactive DLC labeling steps ───────────────────────────────────────\n',
        '    camera_label_steps = {f"label-{c.lower()}" for c in cameras if c != ref_cam}\n',
        '    camera_label_steps.update({"label-face", "label-front", "label-mirrorside"})\n',
        '    if step == "dlc-label" or step in camera_label_steps:\n',
        '        return steps.run_dlc_label(step, cameras, ref_cam, projects_root, cfg)\n\n',
        '    # ── build secondary DLC projects ─────────────────────────────────────────\n',
        '    if step == "build-secondary":\n',
        '        return steps.run_build_secondary(analysis_root, projects_root, paths, ref_cam)\n\n',
        '    # ── build LP projects from all labeled DLC projects ───────────────────────\n',
        '    if step == "build-lp":\n',
        '        return steps.run_build_lp(cfg, paths, projects_root, cameras, ref_cam, lp_cfg)\n\n',
        '    # ── LP training ───────────────────────────────────────────────────────────\n',
        '    if step == "train":\n',
        '        return steps.run_train(cfg, paths, projects_root, cameras, force, train_n, training_mode)\n\n',
        '    # ── Inference ─────────────────────────────────────────────────────────────\n',
        '    if step == "predict":\n',
        '        cameras_list = cfg.get("cameras", [])\n',
        '        return steps.run_predict(cfg, paths, projects_root, analysis_root, cameras_list, force, lp_cfg)\n\n',
        '    # ── Active Learning / Outlier Extraction ──────────────────────────────────\n',
        '    if step == "extract-outliers":\n',
        '        return steps.run_extract_outliers(cfg, paths, analysis_root, cameras)\n\n',
        '    # ── EKS smoothing ─────────────────────────────────────────────────────────\n',
        '    if step == "eks":\n',
        '        return steps.run_eks(cfg, paths, analysis_root, cameras, force, lp_cfg)\n\n',
        '    # ── RAW → Anipose HDF5 ────────────────────────────────────────────────────\n',
        '    if step == "eks2anipose":\n',
        '        return steps.run_eks2anipose(cfg, analysis_root)\n\n',
        '    # ── Anipose calibration ────────────────────────────────────────────────────\n',
        '    if step == "calibrate":\n',
        '        return steps.run_calibrate(cfg, calib_root)\n\n',
        '    # ── Anipose 3D triangulation ───────────────────────────────────────────────\n',
        '    if step == "triangulate":\n',
        '        return steps.run_triangulate(cfg, analysis_root, calib_root)\n\n',
        '    # ── Overlay videos ─────────────────────────────────────────────────────────\n',
        '    if step == "label-videos":\n',
        '        return steps.run_label_videos(cfg, analysis_root, cameras)\n\n',
        '    # ── Auto 3D visualisation (runs after every triangulate) ──────────────────\n',
        '    if step == "visualize-3d":\n',
        '        return steps.run_visualize_3d(cfg, analysis_root, visualize_3d_options)\n\n',
        '    raise ValueError(f"Unknown step: {step!r}")\n'
    ])

    out_lines.extend(lines[2324:])

    with open(in_file, "w", encoding="utf-8") as f:
        f.writelines(out_lines)

if __name__ == "__main__":
    rewrite_orchestrator()
