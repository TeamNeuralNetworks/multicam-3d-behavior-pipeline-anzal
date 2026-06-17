import ast

with open("src/behavior_pipeline/pipeline/orchestrator.py") as f:
    source = f.read()

funcs_to_delete = {
    "_configured_bodyparts", "_require_configured_bodyparts", "_validate_dlc_bodyparts",
    "_eks_ensemble_count", "_eks_used_slot_labels",
    "_load_toml_file", "_format_toml_value", "_write_toml_file",
    "_normalize_frame_selection", "_set_dlc_numframes", "_dlc_frame_files",
    "_extract_dlc_frames", "_patch_dlc_video_sets", "_dlc_expected_frame_dirs",
    "_extract_dlc_frames_by_video"
}

tree = ast.parse(source)
lines = source.splitlines()

ranges_to_delete = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in funcs_to_delete:
        start = node.lineno - 1
        end = node.end_lineno
        ranges_to_delete.append((start, end))

ranges_to_delete.sort(reverse=True)

for start, end in ranges_to_delete:
    del lines[start:end]

with open("src/behavior_pipeline/pipeline/orchestrator.py", "w") as f:
    f.write("\n".join(lines) + "\n")
