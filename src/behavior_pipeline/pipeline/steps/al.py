import logging

logger = logging.getLogger(__name__)

def run_extract_outliers(cfg, paths, analysis_root, cameras):
    from behavior_pipeline.pipeline import active_learning as _al
    return _al.extract_diverse_outliers(analysis_root, cameras, paths, cfg)
