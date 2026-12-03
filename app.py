
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Customer Churn Prediction API")

MODEL_PATH = Path(__file__).resolve().parent / "classifier.joblib"


class CustomerData(BaseModel):
    CreditScore: int = Field(ge=0)
    Gender: int = Field(ge=0, le=1)
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=0)
    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)
    EstimatedSalary: float = Field(ge=0)


@app.post("/predict")
def predict(customer: CustomerData):
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained model not found. Train the model first.",
        )

    try:
        model = joblib.load(MODEL_PATH)

        data = pd.DataFrame([customer.model_dump()])

        # Match the feature order used during training
        if hasattr(model, "feature_names_in_"):
            expected = list(model.feature_names_in_)
            missing = set(expected) - set(data.columns)
            if missing:
                raise HTTPException(
                    status_code=422,
                    detail=f"Missing model features: {sorted(missing)}",
                )
            data = data[expected]

        prediction = int(model.predict(data)[0])

        return {
            "prediction": prediction,
            "message": (
                "Customer is predicted to leave"
                if prediction == 1
                else "Customer is predicted to stay"
            ),
        }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the API server logs.",
        ) from exc
