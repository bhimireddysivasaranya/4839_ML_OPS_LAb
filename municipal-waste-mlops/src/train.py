"""Train validation-selected regression pipelines and track runs in MLflow."""
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV

from src.features import FEATURE_SETS
from src.preprocessing import PROJECT_ROOT, build_model_pipeline, model_inputs

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
MLFLOW_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME = "municipal-waste-volume"


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "validation_rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "validation_mae": float(mean_absolute_error(actual, predicted)),
        "validation_r2": float(r2_score(actual, predicted)),
    }


def _estimators() -> dict[str, Any]:
    """Return reproducible starter configurations for all required algorithms."""
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=2, random_state=21, n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=21),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=120, min_samples_leaf=2, random_state=21, n_jobs=-1
        ),
    }


def _log_run(
    pipeline: Any, algorithm: str, version: str, feature_set: str,
    metrics: dict[str, float], parameters: dict[str, Any],
) -> None:
    """Record real validation metrics and a serialized model in the active run."""
    mlflow.log_params({
        "dataset_version": version,
        "algorithm": algorithm,
        "feature_combination": feature_set,
        "parameters": json.dumps(parameters, sort_keys=True, default=str),
    })
    mlflow.log_metrics(metrics)
    mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")


def train_models() -> pd.DataFrame:
    """Train candidates on training splits; select only by validation RMSE.

    Locked test files are not read here. The selected complete pipeline and the
    strongest validation Ridge pipeline are saved separately for final testing.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    records: list[dict[str, Any]] = []
    best_pipeline: Any = None
    best_row: dict[str, Any] | None = None
    best_ridge_pipeline: Any = None
    best_ridge_rmse = float("inf")

    # Evaluate every algorithm and feature set against each version's validation set.
    for version in ("v1", "v2"):
        train_frame = pd.read_csv(SPLIT_DIR / f"waste_{version}_train.csv")
        validation_frame = pd.read_csv(SPLIT_DIR / f"waste_{version}_validation.csv")
        X_train, y_train = model_inputs(train_frame)
        X_valid, y_valid = model_inputs(validation_frame)

        for feature_set in FEATURE_SETS:
            for algorithm, estimator in _estimators().items():
                pipeline = build_model_pipeline(estimator, feature_set)
                pipeline.fit(X_train, y_train)
                metrics = _metrics(y_valid, pipeline.predict(X_valid))
                params = pipeline.named_steps["model"].get_params(deep=False)
                row = {
                    "dataset_version": version,
                    "algorithm": algorithm,
                    "feature_combination": feature_set,
                    **metrics,
                    "hyperparameters": json.dumps(params, sort_keys=True, default=str),
                }
                with mlflow.start_run(run_name=f"{version}-{algorithm}-{feature_set}"):
                    _log_run(pipeline, algorithm, version, feature_set, metrics, params)
                records.append(row)

                if metrics["validation_rmse"] < best_ridge_rmse and algorithm == "Ridge":
                    best_ridge_rmse = metrics["validation_rmse"]
                    best_ridge_pipeline = pipeline

                if best_row is None or metrics["validation_rmse"] < best_row["validation_rmse"]:
                    best_row = row
                    best_pipeline = pipeline

        # Tune a Gradient Boosting candidate using training data only. CV folds
        # never include validation or locked-test observations.
        if version == "v1":
            feature_set = "engineered"
            tuned = build_model_pipeline(GradientBoostingRegressor(random_state=21), feature_set)
            search = GridSearchCV(
                tuned,
                {
                    "model__n_estimators": [80, 140],
                    "model__max_depth": [2, 3],
                    "model__learning_rate": [0.05, 0.1],
                },
                scoring="neg_root_mean_squared_error",
                cv=3,
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            tuned_pipeline = search.best_estimator_
            metrics = _metrics(y_valid, tuned_pipeline.predict(X_valid))
            params = tuned_pipeline.named_steps["model"].get_params(deep=False)
            row = {
                "dataset_version": version,
                "algorithm": "GradientBoosting (GridSearchCV)",
                "feature_combination": feature_set,
                **metrics,
                "hyperparameters": json.dumps(params, sort_keys=True, default=str),
            }
            with mlflow.start_run(run_name="v1-gradientboosting-engineered-tuned"):
                _log_run(tuned_pipeline, row["algorithm"], version, feature_set, metrics, params)
                mlflow.log_param("cv", "3-fold; training split only")
            records.append(row)
            if best_row is None or metrics["validation_rmse"] < best_row["validation_rmse"]:
                best_row = row
                best_pipeline = tuned_pipeline

    if best_pipeline is None or best_row is None or best_ridge_pipeline is None:
        raise RuntimeError("No model candidates were trained; check that split CSVs exist")

    results = pd.DataFrame(records).sort_values("validation_rmse").reset_index(drop=True)
    results.to_csv(REPORT_DIR / "validation_results.csv", index=False)
    joblib.dump(best_pipeline, MODEL_DIR / "final_model.joblib")
    joblib.dump(best_ridge_pipeline, MODEL_DIR / "ridge_baseline.joblib")
    metadata = {
        "selection_metric": "validation_rmse",
        "selected_model": {
            key: value for key, value in best_row.items() if key != "hyperparameters"
        },
        "selected_hyperparameters": json.loads(best_row["hyperparameters"]),
        "ridge_baseline_validation_rmse": best_ridge_rmse,
        "experiment_name": EXPERIMENT_NAME,
    }
    (MODEL_DIR / "selected_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Registration is optional: file-backed MLflow stores may not support a registry.
    try:
        with mlflow.start_run(run_name="selected-model-registration"):
            mlflow.log_params({
                "dataset_version": best_row["dataset_version"],
                "algorithm": best_row["algorithm"],
                "feature_combination": best_row["feature_combination"],
            })
            mlflow.log_metrics({
                key: float(best_row[key])
                for key in ("validation_rmse", "validation_mae", "validation_r2")
            })
            mlflow.sklearn.log_model(
                sk_model=best_pipeline,
                artifact_path="selected_model",
                registered_model_name="MunicipalWasteVolumeRegressor",
            )
    except Exception as error:  # Keep the saved model usable when registry is unavailable.
        print(f"MLflow model registration is unavailable; model was saved locally: {error}")

    print(f"Selected by validation RMSE: {best_row['algorithm']} / {best_row['dataset_version']} / {best_row['feature_combination']}")
    print(f"Validation RMSE: {best_row['validation_rmse']:.4f}")
    print(f"Saved final and Ridge pipelines under {MODEL_DIR}")
    return results


if __name__ == "__main__":
    train_models()
