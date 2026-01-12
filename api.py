import logging
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pickle
import numpy as np
from datetime import datetime
import time
from typing import List

LOG_FILE = "logs/api.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)



# Create API
app = FastAPI(title="Fraud Detection API")

# Load model
with open('models/isolation_forest.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

logger.info("Models loaded successfully")

# Define input format
class Transaction(BaseModel):
    amount: float = Field(..., gt=0)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    distance_from_home: float = Field(..., ge=0)
    merchant_category: str
    
    class Config:
        schema_extra = {
            "example": {
                "amount": 5000.00,
                "hour": 14,
                "day_of_week": 2,
                "distance_from_home": 12.5,
                "merchant_category": "electronics"
            }
        }

class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: str
    reasoning: List[str]
    prediction_time_ms: float
    timestamp: str

# Home page
@app.get("/", include_in_schema=False)
def home():
    return {
        "service": "Fraud Detection API",
        "message": "Welcome! Use the /predict endpoint to check transactions for fraud.",
        "docs": "Visit /docs for interactive API documentation"
    }

# Health check
@app.get("/health", include_in_schema=False)
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "purpose": "Health check endpoint for monitoring systems"
    }

# Prediction endpoint
@app.post(
     "/predict",
     response_model=PredictionResponse, 
     tags=["Fraud Detection"], 
     summary="Predict if a transaction is fraudulent"
     )
def predict_fraud(transaction: Transaction):
    start_time = time.time()
    
    logger.info(
      f"Request received | amount={transaction.amount}, "
      f"hour={transaction.hour}, "
      f"day={transaction.day_of_week}, "
      f"distance={transaction.distance_from_home}, "
      f"category={transaction.merchant_category}"
    )


    try:
        # Create features
        is_weekend = 1 if transaction.day_of_week in [5, 6] else 0
        is_night = 1 if transaction.hour in [0, 1, 2, 3, 4, 5] else 0
        amount_log = np.log1p(transaction.amount)
        distance_log = np.log1p(transaction.distance_from_home)
        is_far = 1 if transaction.distance_from_home > 50 else 0
        
        # Category risk
        category_risk_map = {
            'grocery': 0.01, 'electronics': 0.05, 'gas': 0.01,
            'restaurant': 0.02, 'retail': 0.02, 'jewelry': 0.08,
            'luxury_goods': 0.10, 'online': 0.04, 'travel': 0.03
        }
        category_risk = category_risk_map.get(transaction.merchant_category, 0.02)
        
        # Create feature array
        features = np.array([[
            transaction.amount,
            transaction.hour,
            transaction.day_of_week,
            transaction.distance_from_home,
            is_weekend,
            is_night,
            amount_log,
            distance_log,
            is_far,
            category_risk
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        is_fraud = (prediction == -1)
        
        # Get score
        score = model.score_samples(features_scaled)[0]
        if score < -0.25:
            fraud_probability = 0.85
        elif score < -0.15:
            fraud_probability = 0.65
        elif score < -0.05:
            fraud_probability = 0.45
        else:
            fraud_probability = 0.20
        
        # Risk level
        if fraud_probability > 0.8:
            risk_level = "CRITICAL"
        elif fraud_probability > 0.6:
            risk_level = "HIGH"
        elif fraud_probability > 0.4:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"
        
        # Reasoning
        reasons = []
        if transaction.amount > 10000:
            reasons.append(f"Large amount: ₹{transaction.amount:,.2f}")
        if is_night:
            reasons.append(f"Late night: {transaction.hour}:00")
        if is_far:
            reasons.append(f"Far from home: {transaction.distance_from_home} km")
        if transaction.merchant_category in ['jewelry', 'luxury_goods']:
            reasons.append(f"High-risk category: {transaction.merchant_category}")
        
        if not reasons:
            reasons.append("No significant risk factors")
        
        # Calculate time
        prediction_time = (time.time() - start_time) * 1000
        
        logger.info(
           f"Prediction result | fraud={is_fraud}, "
           f"prob={fraud_probability:.4f}, "
           f"risk={risk_level}, "
           f"time_ms={prediction_time:.2f}"
        )


        return {
            "is_fraud": bool(is_fraud),
            "fraud_probability": round(float(fraud_probability), 4),
            "risk_level": risk_level,
            "reasoning": reasons,
            "prediction_time_ms": round(prediction_time, 2),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
      logger.error(f"Prediction failed: {str(e)}", exc_info=True)
      raise HTTPException(status_code=500, detail="Internal server error")


# Run this if executed directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)