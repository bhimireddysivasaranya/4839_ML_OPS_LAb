"""Checks for generated datasets; generate them before running pytest."""
from pathlib import Path

import pandas as pd
import pytest

from src.features import INPUT_COLUMNS
from src.preprocessing import VALID_RANGES, validate_input_frame

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = ["record_id", *INPUT_COLUMNS, "collection_volume_m3"]


@pytest.mark.parametrize(("version", "expected_rows"), [("v1", 800), ("v2", 400)])
def test_dataset_shape_columns_and_ranges(version: str, expected_rows: int) -> None:
    path = ROOT / "data" / "raw" / f"waste_{version}.csv"
    assert path.is_file(), f"Run python -m src.generate_data first; missing {path}"
    frame = pd.read_csv(path)
    assert len(frame) == expected_rows
    assert set(REQUIRED_COLUMNS).issubset(frame.columns)
    validate_input_frame(frame)
    assert frame["collection_volume_m3"].notna().all()
    assert frame["record_id"].is_unique
    for column, (low, high) in VALID_RANGES.items():
        assert frame[column].between(low, high).all()
