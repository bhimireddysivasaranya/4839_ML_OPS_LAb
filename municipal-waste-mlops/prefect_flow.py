"""Prefect orchestration for generation through final model evaluation."""
import logging
from pathlib import Path

from prefect import flow, task

from src.evaluate import evaluate_models
from src.features import PROJECT_ROOT as FEATURES_ROOT, save_feature_datasets
from src.generate_data import generate_datasets
from src.preprocessing import PROJECT_ROOT, split_datasets, validate_input_frame
from src.train import train_models

logger = logging.getLogger("municipal_waste_flow")


@task(name="generate-datasets")
def generate_task() -> str:
    try:
        v1, v2 = generate_datasets()
        return f"Generated V1={len(v1)} and V2={len(v2)} rows"
    except Exception:
        logger.exception("Dataset generation failed")
        raise


@task(name="validate-datasets")
def validate_task(_: str) -> str:
    import pandas as pd

    try:
        for version, expected_rows in (("v1", 800), ("v2", 400)):
            frame = pd.read_csv(PROJECT_ROOT / "data" / "raw" / f"waste_{version}.csv")
            validate_input_frame(frame)
            if len(frame) != expected_rows:
                raise ValueError(f"{version} has {len(frame)} records; expected {expected_rows}")
            if "collection_volume_m3" not in frame or "record_id" not in frame:
                raise ValueError(f"{version} is missing target or identifier")
        return "Both dataset versions passed schema, range, and size checks"
    except Exception:
        logger.exception("Dataset validation failed")
        raise


@task(name="generate-features")
def feature_task(_: str) -> str:
    try:
        save_feature_datasets()
        return f"Feature datasets saved under {FEATURES_ROOT / 'data' / 'processed'}"
    except Exception:
        logger.exception("Feature generation failed")
        raise


@task(name="split-datasets")
def split_task(_: str) -> str:
    try:
        split_datasets()
        return "Created independent 60/20/20 train/validation/test splits"
    except Exception:
        logger.exception("Dataset splitting failed")
        raise


@task(name="train-and-log-models")
def train_task(_: str) -> str:
    try:
        result = train_models()
        return f"Trained and logged {len(result)} candidate runs in MLflow"
    except Exception:
        logger.exception("Model training or MLflow logging failed")
        raise


@task(name="verify-mlflow-logging")
def logging_task(_: str) -> str:
    try:
        import mlflow
        mlflow.set_tracking_uri((PROJECT_ROOT / "mlruns").as_uri())
        experiment = mlflow.get_experiment_by_name("municipal-waste-volume")
        if experiment is None:
            raise RuntimeError("The expected MLflow experiment was not created")
        return f"MLflow experiment ready: {experiment.name}"
    except Exception:
        logger.exception("MLflow evidence check failed")
        raise


@task(name="evaluate-frozen-models")
def evaluate_task(_: str) -> str:
    try:
        results = evaluate_models()
        return f"Evaluated frozen models on {len(results)} dataset/model combinations"
    except Exception:
        logger.exception("Final model evaluation failed")
        raise


@flow(name="municipal-waste-mlops")
def municipal_waste_flow() -> str:
    """Run each dependent stage in order; any failure stops the flow clearly."""
    generated = generate_task()
    validated = validate_task(generated)
    featured = feature_task(validated)
    split = split_task(featured)
    trained = train_task(split)
    logged = logging_task(trained)
    return evaluate_task(logged)


if __name__ == "__main__":
    print(municipal_waste_flow())
