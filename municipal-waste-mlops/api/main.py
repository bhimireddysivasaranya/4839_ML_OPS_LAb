"""FastAPI service for the frozen municipal waste regression pipeline."""
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from src.features import INPUT_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"
app = FastAPI(title="Municipal Waste Volume API", version="1.0.0")


class WasteRequest(BaseModel):
    """One observation with the same physical bounds as generated data."""
    model_config = ConfigDict(extra="forbid")

    households_served: Annotated[StrictInt, Field(ge=100, le=2500)]
    commercial_units: Annotated[StrictInt, Field(ge=0, le=300)]
    days_since_collection: Annotated[StrictInt, Field(ge=1, le=4)]
    previous_fill_level: Annotated[float, Field(ge=0, le=80)]
    footfall_index: Annotated[float, Field(ge=0, le=100)]
    recycling_participation: Annotated[float, Field(ge=0, le=80)]
    rainfall: Annotated[float, Field(ge=0, le=45)]
    public_event: Annotated[StrictInt, Field(ge=0, le=1)]


class PredictionResponse(BaseModel):
    predicted_collection_volume_m3: float
    unit: str = "m3"


def load_model():
    """Load the model on demand so the API can start before training is run."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, bool | str]:
    """Report service and saved-model availability without loading the model."""
    available = MODEL_PATH.is_file()
    return {"status": "ok" if available else "model_not_ready", "model_available": available}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: WasteRequest) -> PredictionResponse:
    """Validate one request and return its predicted collection volume."""
    try:
        model = load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    row = pd.DataFrame([request.model_dump()], columns=INPUT_COLUMNS)
    prediction = float(model.predict(row)[0])
    return PredictionResponse(predicted_collection_volume_m3=prediction)
