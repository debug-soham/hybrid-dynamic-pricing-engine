import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explainability import get_shap_explanation, optimize_description

# Instantiate FastAPI application
app = FastAPI(
    title="Hybrid Dynamic Pricing & Valuation Engine API",
    description="FastAPI service for estimating and explaining listing prices using tabular metadata and unstructured text features.",
    version="1.0.0"
)

# Global variable to store loaded model pipeline
pipeline = None
MODEL_PATH = "models/pricing_pipeline.joblib"

@app.on_event("startup")
def load_model():
    global pipeline
    if os.path.exists(MODEL_PATH):
        print(f"Loading pricing pipeline from {MODEL_PATH}...")
        pipeline = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        print(f"WARNING: Model file not found at {MODEL_PATH}. Please run training first!")

# Pydantic input schema
class ListingInput(BaseModel):
    sqft: float = Field(..., description="Square footage", example=1500)
    bedrooms: int = Field(..., description="Number of bedrooms", example=3)
    bathrooms: float = Field(..., description="Number of bathrooms", example=2.0)
    condition_rating: int = Field(..., description="Condition rating from 1 to 5", example=4)
    neighborhood_tier: str = Field(..., description="Neighborhood tier: Urban, Suburban, or Rural", example="Suburban")
    description: str = Field(..., description="Listing description text", example="Beautiful, modern kitchen with premium finishes.")
    review_snippet: str = Field(..., description="User review snippet", example="Absolutely loved living here! Very clean.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "sqft": 1500,
                "bedrooms": 3,
                "bathrooms": 2.0,
                "condition_rating": 4,
                "neighborhood_tier": "Suburban",
                "description": "Stunning luxury home with panoramic city views and premium finishes.",
                "review_snippet": "Beautiful, clean, and spacious property. Highly recommended!"
            }
        }
    }

# API Endpoints
@app.get("/health")
def health_check():
    """
    Checks backend health and checks whether the ML model pipeline is loaded.
    """
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None
    }

@app.post("/predict")
def predict_price(input_data: ListingInput):
    """
    Predicts the price of a listing based on structured and text features.
    """
    global pipeline
    if pipeline is None:
        # Attempt to load model on demand if not already loaded
        if os.path.exists(MODEL_PATH):
            pipeline = joblib.load(MODEL_PATH)
        else:
            raise HTTPException(status_code=503, detail="Pricing model pipeline not found. Please train the model first.")
            
    # Convert input pydantic object to dataframe format required by the pipeline
    input_dict = input_data.model_dump()
    df = pd.DataFrame([input_dict])
    
    try:
        prediction = pipeline.predict(df)[0]
        return {
            "predicted_price": round(float(prediction), 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/explain")
def explain_prediction(input_data: ListingInput):
    """
    Returns predicted price, local SHAP explanation values, and listing description optimization feedback.
    """
    global pipeline
    if pipeline is None:
        if os.path.exists(MODEL_PATH):
            pipeline = joblib.load(MODEL_PATH)
        else:
            raise HTTPException(status_code=503, detail="Pricing model pipeline not found. Please train the model first.")
            
    input_dict = input_data.model_dump()
    df = pd.DataFrame([input_dict])
    
    try:
        # Get prediction
        prediction = pipeline.predict(df)[0]
        
        # Get SHAP explanation
        shap_explanations = get_shap_explanation(pipeline, df)
        
        # Get description optimization recommendations
        optimization = optimize_description(input_data.description, pipeline)
        
        return {
            "predicted_price": round(float(prediction), 2),
            "shap_explanation": shap_explanations,
            "keyword_optimization": optimization
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability evaluation failed: {str(e)}")
