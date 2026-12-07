"""Final evaluation of frozen model artifacts on untouched locked test splits."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import PROJECT_ROOT, model_inputs

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"


def _score(model_name: str, dataset_name: str, actual: pd.Series, predicted: np.ndarray) -> dict[str, float | str]:
    return {
        "model": model_name,
        "test_dataset": dataset_name,
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "records": int(len(actual)),
    }


def evaluate_models() -> pd.DataFrame:
    """Score the frozen selected pipeline and Ridge baseline; never refit them."""
    final_model = joblib.load(MODEL_DIR / "final_model.joblib")
    ridge_model = joblib.load(MODEL_DIR / "ridge_baseline.joblib")
    tests: dict[str, pd.DataFrame] = {
        version.upper(): pd.read_csv(SPLIT_DIR / f"waste_{version}_test.csv")
        for version in ("v1", "v2")
    }
    tests["POOLED"] = pd.concat(tests.values(), ignore_index=True)
    results: list[dict[str, float | str]] = []

    for dataset_name, frame in tests.items():
        X_test, y_test = model_inputs(frame)
        results.append(_score("Selected model", dataset_name, y_test, final_model.predict(X_test)))
        results.append(_score("Ridge baseline", dataset_name, y_test, ridge_model.predict(X_test)))

    comparison = pd.DataFrame(results)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(REPORT_DIR / "final_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print(f"Saved locked-test comparison to {REPORT_DIR / 'final_comparison.csv'}")
    return comparison


if __name__ == "__main__":
    evaluate_models()
