"""Checks the persisted trained pipeline; train before running pytest."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import INPUT_COLUMNS
from src.preprocessing import PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "waste_v1.csv"


def test_saved_model_predicts_numeric_values() -> None:
    if not MODEL_PATH.is_file() or not DATA_PATH.is_file():
        pytest.fail("Run data generation and model training before running pytest")
    model = joblib.load(MODEL_PATH)
    frame = pd.read_csv(DATA_PATH).loc[:4, INPUT_COLUMNS]
    predictions = model.predict(frame)
    assert predictions.shape == (5,)
    assert np.issubdtype(predictions.dtype, np.number)
    assert np.isfinite(predictions).all()
