"""
tests/test_metadata_sidecars.py
===============================
Unit tests for metadata sidecar reading and writing logic.
"""
import json
import pytest
from pathlib import Path
from behavior_pipeline.pipeline.orchestrator import _write_metadata_sidecar

def test_write_metadata_sidecar(tmp_path):
    """Verifies that the sidecar file is written next to the target file with the correct extension and payload."""
    target_file = tmp_path / "predictions.csv"
    
    metadata = {
        "pipeline_step": "predict",
        "model_tag": "v1_test",
        "mode": "multiview",
        "ensemble_slots": ["model1", "model2"]
    }
    _write_metadata_sidecar(target_file, metadata)
    
    sidecar_file = tmp_path / "predictions.metadata.json"
    assert sidecar_file.exists()
    
    with open(sidecar_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
        
    assert loaded["pipeline_step"] == "predict"
    assert loaded["model_tag"] == "v1_test"
    assert loaded["mode"] == "multiview"
    assert len(loaded["ensemble_slots"]) == 2

def test_write_metadata_sidecar_preserves_target_content(tmp_path):
    """Verifies that writing a sidecar does not overwrite or corrupt the target CSV."""
    target_file = tmp_path / "predictions.csv"
    target_file.write_text("dummy,csv,content\n1,2,3")
    
    metadata = {"pipeline_step": "eks"}
    _write_metadata_sidecar(target_file, metadata)
    
    # Target CSV must be completely untouched
    assert target_file.read_text() == "dummy,csv,content\n1,2,3"
