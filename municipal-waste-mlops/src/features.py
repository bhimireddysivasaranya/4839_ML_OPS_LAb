"""Reusable feature engineering shared by training and inference."""
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_COLUMNS = [
    "households_served", "commercial_units", "days_since_collection",
    "previous_fill_level", "footfall_index", "recycling_participation",
    "rainfall", "public_event",
]
FEATURE_SETS: dict[str, list[str]] = {
    "original": INPUT_COLUMNS.copy(),
    "engineered": INPUT_COLUMNS + [
        "estimated_household_load", "commercial_activity", "collection_delay_load"
    ],
    "selected": [
        "estimated_household_load", "commercial_activity", "collection_delay_load",
        "rainfall", "public_event",
    ],
}


def transform_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return input features plus three deterministic derived features.

    The target and record identifier are deliberately ignored. This is the one
    feature-engineering implementation used by offline training and serving.
    """
    missing = sorted(set(INPUT_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    result = data.loc[:, INPUT_COLUMNS].copy()
    result["estimated_household_load"] = (
        result["households_served"] * result["previous_fill_level"] / 100.0
    )
    result["commercial_activity"] = (
        result["commercial_units"] * result["footfall_index"] / 100.0
    )
    result["collection_delay_load"] = (
        result["days_since_collection"] * result["previous_fill_level"]
    )
    return result


class FeatureTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn-compatible transformer that selects a named feature set."""

    def __init__(self, feature_set: str = "engineered") -> None:
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureTransformer":
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        self.feature_names_out_ = FEATURE_SETS[self.feature_set].copy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        engineered = transform_features(X)
        return engineered.loc[:, FEATURE_SETS[self.feature_set]].copy()

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {self.feature_set}")
        return FEATURE_SETS[self.feature_set].copy()


def save_feature_datasets() -> None:
    """Write feature-store CSVs with identifiers and target kept as metadata."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    for version in ("v1", "v2"):
        frame = pd.read_csv(raw_dir / f"waste_{version}.csv")
        features = transform_features(frame)
        output = pd.concat(
            [frame[["record_id"]].reset_index(drop=True), features.reset_index(drop=True),
             frame[["collection_volume_m3"]].reset_index(drop=True)],
            axis=1,
        )
        output.to_csv(output_dir / f"waste_{version}_features.csv", index=False)


if __name__ == "__main__":
    save_feature_datasets()
    print(f"Feature datasets saved under {PROJECT_ROOT / 'data' / 'processed'}")
