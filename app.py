from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
from pathlib import Path
import joblib

from preprocessing import preprocess_input

# Load the trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "final_model.joblib")

# Create FastAPI application
app = FastAPI(
    title="Predictive Maintenance API",
    description="API for predicting machine failures using the AI4I 2020 dataset",
    version="1.0"
)

# Input format
class MachineInput(BaseModel):
    air_temperature: float = Field(gt=0, allow_inf_nan=False)
    process_temperature: float = Field(gt=0, allow_inf_nan=False)
    rotational_speed: float = Field(ge=0, allow_inf_nan=False)
    torque: float = Field(ge=0, allow_inf_nan=False)
    tool_wear: float = Field(ge=0, allow_inf_nan=False)
    type: Literal["L", "M", "H"]


# Prediction labels
FAILURE_LABELS = {
    0: "Normal",
    1: "Tool Wear Failure (TWF)",
    2: "Heat Dissipation Failure (HDF)",
    3: "Power Failure (PWF)",
    4: "Overstrain Failure (OSF)"
}


# Home route
@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance API is running",
        "docs": "/docs"
    }


# Health check
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# Prediction route
@app.post("/predict")
def predict(data: MachineInput):

    # Convert API input into the format expected by preprocessing.py
    input_data = {
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear,
        "Type": data.type
    }

    # Apply the same preprocessing used during training
    processed_data = preprocess_input(input_data)

    # Make prediction
    prediction = int(model.predict(processed_data)[0])

    # Convert prediction into readable label
    result = FAILURE_LABELS[prediction]

    return {
        "prediction": prediction,
        "failure_type": result
    }
