"""Input validation, deterministic data splits, and sklearn preprocessing."""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_SETS, FeatureTransformer, INPUT_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_COLUMN = "collection_volume_m3"
ID_COLUMN = "record_id"
VALID_RANGES = {
    "households_served": (100, 2500),
    "commercial_units": (0, 300),
    "days_since_collection": (1, 4),
    "previous_fill_level": (0, 80),
    "footfall_index": (0, 100),
    "recycling_participation": (0, 80),
    "rainfall": (0, 45),
    "public_event": (0, 1),
}
INTEGER_COLUMNS = {"households_served", "commercial_units", "days_since_collection", "public_event"}


def validate_input_frame(frame: pd.DataFrame) -> None:
    """Raise ValueError for missing, non-numeric, non-finite, or out-of-range data."""
    missing = sorted(set(INPUT_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    for column, (low, high) in VALID_RANGES.items():
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must contain finite numeric values")
        if ((values < low) | (values > high)).any():
            raise ValueError(f"{column} must be between {low} and {high}")
        if column in INTEGER_COLUMNS and not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} must contain whole numbers")


def split_datasets() -> None:
    """Create independent, deterministic 60/20/20 splits for V1 and V2."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    split_dir = PROJECT_ROOT / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for version in ("v1", "v2"):
        frame = pd.read_csv(raw_dir / f"waste_{version}.csv")
        validate_input_frame(frame)
        train, remainder = train_test_split(frame, test_size=0.4, random_state=21)
        validation, test = train_test_split(remainder, test_size=0.5, random_state=21)
        for name, part in (("train", train), ("validation", validation), ("test", test)):
            part.sort_values("record_id").to_csv(
                split_dir / f"waste_{version}_{name}.csv", index=False
            )


def build_preprocessor(feature_set: str) -> ColumnTransformer:
    """Create numeric imputation and scaling, fitted only within train pipeline."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    columns = FEATURE_SETS[feature_set]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer(
        [("numeric", numeric_pipeline, columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(estimator: Any, feature_set: str) -> Pipeline:
    """Wrap feature engineering, training-only preprocessing, and estimator."""
    return Pipeline([
        ("feature_engineering", FeatureTransformer(feature_set=feature_set)),
        ("preprocessing", build_preprocessor(feature_set)),
        ("model", estimator),
    ])


def model_inputs(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate validated predictors and target without leaking metadata."""
    validate_input_frame(frame)
    if TARGET_COLUMN not in frame:
        raise ValueError(f"Training data must include {TARGET_COLUMN}")
    X = frame.loc[:, INPUT_COLUMNS].copy()
    y = pd.to_numeric(frame[TARGET_COLUMN], errors="raise").astype(float)
    return X, y


if __name__ == "__main__":
    split_datasets()
    print(f"Train/validation/test splits saved under {PROJECT_ROOT / 'data' / 'splits'}")
