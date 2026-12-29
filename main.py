
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


# Logging
log = logging.getLogger(__name__)

# Model file path
MODEL_PATH = Path(__file__).with_name("titanic_model.pkl")


# Allowed values
PassengerClass = Literal[1, 2, 3]
Gender = Literal["male", "female"]
Embarkation = Literal["C", "Q", "S"]


# 1. Input validation
class Features(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    Age: float | None = Field(default=None, ge=0)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)
    Fare: float = Field(ge=0)
    Pclass: PassengerClass
    Sex: Gender
    Embarked: Embarkation | None = None


# 2. Batch input
class Batch(BaseModel):

    model_config = ConfigDict(extra="forbid")

    items: list[Features] = Field(
        min_length=1,
        max_length=100
    )


# 3. Prediction response
class Prediction(BaseModel):

    prediction: Literal["Survived", "Not Survived"]

    survival_probability: float = Field(
        ge=0,
        le=1
    )


# 4. Batch prediction response
class BatchPrediction(BaseModel):

    predictions: list[Prediction]


# 5. Load trained model
@asynccontextmanager
async def lifespan(app: FastAPI):

    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found: {MODEL_PATH}"
        )

    app.state.model = joblib.load(MODEL_PATH)

    log.info("Titanic model loaded successfully")

    yield


# 6. Create FastAPI application
app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Predict Titanic passenger survival using Machine Learning",
    version="1.0.0",
    lifespan=lifespan
)


# 7. Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv(
            "FRONTEND_ORIGIN",
            "http://localhost:8080"
        )
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


# 8. Prediction function
def infer(items: list[Features]) -> list[Prediction]:

    try:

        frame = pd.DataFrame(
            [item.model_dump() for item in items]
        )

        # Load model
        model = app.state.model

        # Get probability of survival
        yes_column = list(model.classes_).index(1)

        probabilities = model.predict_proba(frame)[:, yes_column]

        results = []

        for score in probabilities:

            results.append(
                Prediction(
                    prediction=(
                        "Survived" if score >= 0.5
                        else "Not Survived"
                    ),
                    survival_probability=float(score)
                )
            )

        return results

    except Exception:

        log.exception("Titanic prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Prediction unavailable"
        )


# 9. Health check endpoint
@app.get("/health")
def health():

    return {
        "status": "ok",
        "message": "Titanic API is running"
    }


# 10. Single passenger prediction
@app.post("/predict")
def predict(features: Features) -> Prediction:

    return infer([features])[0]


# 11. Multiple passenger prediction
@app.post("/batch_predict")
def batch_predict(batch: Batch) -> BatchPrediction:

    return BatchPrediction(
        predictions=infer(batch.items)
    )
