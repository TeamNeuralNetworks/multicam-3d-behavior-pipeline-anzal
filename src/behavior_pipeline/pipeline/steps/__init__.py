import importlib

_STEP_EXPORTS = {
    "run_dlc_setup": (".dlc", "run_dlc_setup"),
    "run_dlc_label": (".dlc", "run_dlc_label"),
    "run_build_secondary": (".dlc", "run_build_secondary"),
    "run_build_lp": (".lp", "run_build_lp"),
    "run_train": (".lp", "run_train"),
    "run_predict": (".lp", "run_predict"),
    "run_eks": (".eks", "run_eks"),
    "run_extract_outliers": (".al", "run_extract_outliers"),
    "run_eks2anipose": (".anipose", "run_eks2anipose"),
    "run_calibrate": (".anipose", "run_calibrate"),
    "run_triangulate": (".anipose", "run_triangulate"),
    "run_visualize_3d": (".anipose", "run_visualize_3d"),
    "run_label_videos": (".postprocess", "run_label_videos"),
}

__all__ = list(_STEP_EXPORTS)


def __getattr__(name: str):
    target = _STEP_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value

