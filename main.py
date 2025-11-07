from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import pickle
import numpy as np
import pandas as pd

# Create FastAPI app
app = FastAPI(
    title="Wine Quality Prediction API",
    description="Predict wine quality class based on chemical properties",
    version="1.0.0"
)

# Load the model and scaler
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    raise Exception("Model or scaler file not found. Ensure model.pkl and scaler.pkl exist in the current directory.")

# Define input data model
class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

    # Updated for Pydantic v2
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "fixed_acidity": 7.4,
                "volatile_acidity": 0.7,
                "citric_acid": 0.0,
                "residual_sugar": 1.9,
                "chlorides": 0.076,
                "free_sulfur_dioxide": 11.0,
                "total_sulfur_dioxide": 34.0,
                "density": 0.9978,
                "pH": 3.51,
                "sulphates": 0.56,
                "alcohol": 9.4
            }
        }
    )

@app.get("/")
async def welcome():
    """Welcome endpoint with basic API information."""
    return {
        "message": "Welcome to the Wine Quality Prediction API",
        "description": "Use this API to predict wine quality based on chemical properties",
        "endpoints": {
            "/": "This welcome message",
            "/predict": "POST endpoint for wine quality prediction",
            "/docs": "Interactive API documentation"
        }
    }

@app.post("/predict")
async def predict_quality(wine: WineFeatures):
    """
    Predict wine quality class based on chemical properties.
    Returns the predicted quality class: Best, Good, Average, or Bad.
    """
    try:
        # Convert input data to numpy array
        features = [[
            wine.fixed_acidity, wine.volatile_acidity, wine.citric_acid,
            wine.residual_sugar, wine.chlorides, wine.free_sulfur_dioxide,
            wine.total_sulfur_dioxide, wine.density, wine.pH,
            wine.sulphates, wine.alcohol
        ]]

        # Scale the features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]

        # Return prediction with confidence scores if available
        confidence_scores = None
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_scaled)[0]
            confidence_scores = dict(zip(['Bad', 'Average', 'Good', 'Best'], probabilities))

        return {
            "quality_class": prediction,
            "confidence_scores": confidence_scores,
            "status": "success"
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error making prediction: {str(e)}")
