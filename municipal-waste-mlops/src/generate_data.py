"""Create the two reproducible synthetic municipal-waste datasets."""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INPUT_RANGES = {
    "households_served": (100, 2500),
    "commercial_units": (0, 300),
    "days_since_collection": (1, 4),
    "previous_fill_level": (0, 80),
    "footfall_index": (0, 100),
    "recycling_participation": (0, 80),
    "rainfall": (0, 45),
}
INTEGER_COLUMNS = {"households_served", "commercial_units", "days_since_collection"}


def _scale_draw(draw: np.ndarray, name: str) -> np.ndarray:
    """Map normalized draws to a feature's physical range and round counts."""
    low, high = INPUT_RANGES[name]
    values = low + draw * (high - low)
    if name in INTEGER_COLUMNS:
        values = np.rint(values).astype(int)
    return values


def generate_dataset(version: str, rows: int, seed: int) -> pd.DataFrame:
    """Generate one dataset; V2 changes four normalized input distributions."""
    if version not in {"v1", "v2"}:
        raise ValueError("version must be 'v1' or 'v2'")

    rng = np.random.default_rng(seed)
    draws: dict[str, np.ndarray] = {}
    for name in INPUT_RANGES:
        low, high = (0.0, 1.0)
        if version == "v2":
            if name in {"commercial_units", "days_since_collection", "footfall_index"}:
                low, high = 0.25, 1.0
            elif name == "recycling_participation":
                low, high = 0.0, 0.75
        draws[name] = rng.uniform(low, high, size=rows)

    data = {name: _scale_draw(draws[name], name) for name in INPUT_RANGES}
    data["public_event"] = rng.binomial(1, 0.5, size=rows).astype(int)
    frame = pd.DataFrame(data)

    # Recompute normalized values after integer rounding so the equation uses
    # exactly the published input values rather than the pre-rounding draws.
    normalized: dict[str, np.ndarray] = {}
    for name, (low, high) in INPUT_RANGES.items():
        normalized[name] = (frame[name].to_numpy(dtype=float) - low) / (high - low)
    a = normalized["households_served"]
    b = normalized["commercial_units"]
    c = normalized["days_since_collection"]
    d = normalized["previous_fill_level"]
    e = normalized["footfall_index"]
    f = normalized["recycling_participation"]
    g = normalized["rainfall"]
    h = frame["public_event"].to_numpy(dtype=float)

    mean_response = (
        2 + 12 * a + 8 * b + 7 * c + 10 * d + 5 * e - 5 * f + 2 * g + 5 * h
        + 18 * a * c + 8 * b * e
    )
    noise = rng.normal(loc=0.0, scale=3.0, size=rows)
    frame["collection_volume_m3"] = np.maximum(0.0, mean_response + noise)
    frame.insert(0, "record_id", [f"{version.upper()}-{index:04d}" for index in range(1, rows + 1)])
    return frame


def generate_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and save V1 and V2 CSVs, returning both frames."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    v1 = generate_dataset("v1", rows=800, seed=42)
    v2 = generate_dataset("v2", rows=400, seed=43)
    v1.to_csv(RAW_DIR / "waste_v1.csv", index=False)
    v2.to_csv(RAW_DIR / "waste_v2.csv", index=False)
    return v1, v2


if __name__ == "__main__":
    first, second = generate_datasets()
    print(f"Saved V1: {first.shape}; V2: {second.shape} in {RAW_DIR}")
