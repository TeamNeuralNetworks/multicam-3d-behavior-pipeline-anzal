import re

with open("src/behavior_pipeline/pipeline/orchestrator.py", "r") as f:
    text = f.read()

# We want to KEEP run_step, _dispatch, _write_metadata_sidecar
# We want to remove all other functions (def init_dynamic_steps..., def load_config...)
# We can do this safely by splitting the file into blocks or just matching

functions_to_remove = [
    "init_dynamic_steps",
    "load_config",
    "resolve_paths",
    "_state_path",
    "load_state",
    "_blank_state",
    "save_state",
    "mark_step",
    "step_done",
    "print_state",
    "_sentinel_exists",
    "_repo_root_from_here",
    "_select_free_gpu",
    "_is_training_complete",
    "_parse_model_slots",
    "_model_slot_dir",
    "_available_model_slots",
    "_select_next_training_slot",
    "_complete_training_slots",
    "_select_training_slots_for_count",
    "_model_slot_label",
    "_filename_token",
    "_prediction_dir_name_from_cfg",
    "_tracking_mode_from_cfg",
    "_relative_path_slug",
    "_require_env",
]

for func in functions_to_remove:
    # Match the function definition and all its indented lines
    pattern = re.compile(rf"^def {func}\(.*?\n(?:^[ \t]+.*?\n|^\s*\n)*", re.MULTILINE | re.DOTALL)
    # The regex won't work well if there's no clear end. A safer way is to find the def, and find the next def or end of file.
    
