
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException

from api.model_loader import load_model_artifacts
from api.schemas import PredictionRequest
from src.data.load_data import COLUMN_NAMES
from src.features.build_features import build_features


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.feature_columns = load_model_artifacts()

    from pathlib import Path
    import joblib

    project_root = Path(__file__).resolve().parents[1]
    constant_path = project_root / "models" / "constant_columns.joblib"

    if not constant_path.exists():
        raise FileNotFoundError(
            f"Preprocessing configuration not found: {constant_path}"
        )

    app.state.constant_columns = joblib.load(constant_path)
    yield


app = FastAPI(
    title="PredictX AI API",
    description="Predictive maintenance API for estimating engine Remaining Useful Life.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    return {
        "message": "Welcome to PredictX AI API",
        "status": "running"
    }


@app.post("/predict")
def predict_rul(request: PredictionRequest):
    history = request.history

    engine_ids = {reading.engine_id for reading in history}

    if len(engine_ids) != 1:
        raise HTTPException(
            status_code=400,
            detail="All readings must belong to the same engine."
        )

    cycles = [reading.cycle for reading in history]

    if len(cycles) != len(set(cycles)):
        raise HTTPException(
            status_code=400,
            detail="Duplicate engine cycles are not allowed."
        )

    if any(cycles[i] >= cycles[i + 1] for i in range(len(cycles) - 1)):
        raise HTTPException(
            status_code=400,
            detail="Engine cycles must be in increasing order."
        )

    engine_id = history[0].engine_id

    raw_records = []

    for reading in history:
        record = reading.model_dump()

        for column in app.state.constant_columns:
            record[column] = 0.0

        raw_records.append(record)

    raw_data = pd.DataFrame(raw_records)

    # Restore the original training column order.
    raw_data = raw_data[COLUMN_NAMES]

    # Apply the training-derived preprocessing configuration.
    processed_data = raw_data.drop(
        columns=app.state.constant_columns
    )

    # Generate the same features used during model training.
    engineered_data = build_features(
        processed_data,
        window_size=5
    )

    latest_record = engineered_data.tail(1)

    model_input = latest_record[
        app.state.feature_columns
    ]

    prediction = float(
        app.state.model.predict(model_input)[0]
    )

    prediction = max(0.0, prediction)

    return {
        "engine_id": engine_id,
        "current_cycle": cycles[-1],
        "predicted_rul_cycles": round(prediction, 2),
        "model": "Random Forest",
        "note": "Research estimate based on NASA C-MAPSS FD001 data."
    }
