"""Predict volumes from a CSV of unseen records using the frozen pipeline."""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features import INPUT_COLUMNS
from src.preprocessing import PROJECT_ROOT, validate_input_frame

MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"


def predict_csv(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Validate input rows and write record IDs with model predictions."""
    frame = pd.read_csv(input_path)
    validate_input_frame(frame)
    model = joblib.load(MODEL_PATH)
    predictions = model.predict(frame.loc[:, INPUT_COLUMNS])
    if "record_id" in frame.columns:
        record_ids = frame["record_id"]
    else:
        record_ids = pd.Series([f"PRED-{i:04d}" for i in range(1, len(frame) + 1)])
    output = pd.DataFrame({
        "record_id": record_ids.to_numpy(),
        "predicted_collection_volume_m3": predictions,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV containing the eight input features")
    parser.add_argument("--output", required=True, type=Path, help="Destination predictions CSV")
    args = parser.parse_args()
    output = predict_csv(args.input, args.output)
    print(f"Wrote {len(output)} predictions to {args.output}")


if __name__ == "__main__":
    main()
