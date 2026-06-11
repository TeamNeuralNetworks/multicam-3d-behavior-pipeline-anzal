import pytest
import pandas as pd
from behavior_pipeline.pipeline import format_utils

def test_empty_data_error_handled_gracefully(tmp_path):
    """Verifies that format_utils gracefully catches EmptyDataError on empty CSVs."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.touch() # Create 0 byte file
    
    # This should raise DataIntegrityError with our custom message instead of crashing with pandas.errors.EmptyDataError
    with pytest.raises(format_utils.DataIntegrityError, match="completely empty"):
        format_utils._read_dlc_csv(empty_csv)

    with pytest.raises(format_utils.DataIntegrityError, match="completely empty"):
        format_utils.eks_to_anipose_h5(empty_csv, tmp_path / "out.h5")
