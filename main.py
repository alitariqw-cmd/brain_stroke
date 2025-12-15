from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import json
import numpy as np
from typing import Optional
import os

app = FastAPI(title="Brain Stroke Prediction API", version="1.0.0")

# Enable CORS for Flutter app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model artifacts
model = None
encoders = None
feature_names = None
model_info = None

def load_artifacts():
    """Load model and supporting files on startup"""
    global model, encoders, feature_names, model_info
    
    try:
        # Load the trained model
        with open('stroke_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load label encoders
        with open('label_encoders.json', 'r') as f:
            encoders = json.load(f)
        
        # Load feature names
        with open('feature_names.json', 'r') as f:
            feature_names = json.load(f)
        
        # Load model info
        with open('model_info.json', 'r') as f:
            model_info = json.load(f)
        
        print("✅ Model artifacts loaded successfully!")
        print(f"   Model type: {type(model).__name__}")
        print(f"   Features: {len(feature_names)}")
        print(f"   Accuracy: {model_info.get('accuracy', 'N/A')}")
        
    except Exception as e:
        print(f"❌ Error loading model artifacts: {str(e)}")
        raise

# Load artifacts on startup
load_artifacts()

class StrokeInput(BaseModel):
    """Input schema for stroke prediction"""
    gender: str  # "Male" or "Female"
    age: float
    hypertension: int  # 0 or 1
    heart_disease: int  # 0 or 1
    ever_married: str  # "Yes" or "No"
    work_type: str  # "Private", "Self-employed", "Govt_job", "children", "Never_worked"
    Residence_type: str  # "Urban" or "Rural"
    avg_glucose_level: float
    bmi: float
    smoking_status: str  # "formerly smoked", "never smoked", "smokes", "Unknown"

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Male",
                "age": 67,
                "hypertension": 0,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.69,
                "bmi": 36.6,
                "smoking_status": "formerly smoked"
            }
        }

class StrokeOutput(BaseModel):
    """Output schema for stroke prediction"""
    prediction: int  # 0 = No Stroke, 1 = Stroke Risk
    probability: float  # Probability of stroke (0-1)
    risk_level: str  # "Low", "Medium", "High"
    message: str

@app.get("/")
def root():
    """Health check endpoint"""
    return {
        "service": "Brain Stroke Prediction API",
        "status": "running",
        "version": "1.0.0",
        "model_accuracy": model_info.get('accuracy', 'N/A') if model_info else 'N/A',
        "endpoints": {
            "/predict": "POST - Predict stroke risk",
            "/health": "GET - Service health check",
            "/model-info": "GET - Model information"
        }
    }

@app.get("/health")
def health_check():
    """Check if model is loaded and ready"""
    if model is None or encoders is None or feature_names is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "healthy",
        "model_loaded": True,
        "features_count": len(feature_names)
    }

@app.get("/model-info")
def get_model_info():
    """Get model information and performance metrics"""
    if model_info is None:
        raise HTTPException(status_code=503, detail="Model info not available")
    return {
        "model_type": type(model).__name__,
        "accuracy": model_info.get('accuracy', 'N/A'),
        "sensitivity": model_info.get('sensitivity', 'N/A'),
        "auc": model_info.get('auc', 'N/A'),
        "features": feature_names,
        "categorical_features": list(encoders.keys()) if encoders else []
    }

@app.post("/predict", response_model=StrokeOutput)
def predict_stroke(input_data: StrokeInput):
    """
    Predict stroke risk based on patient data
    
    Returns:
        - prediction: 0 (No Stroke) or 1 (Stroke Risk)
        - probability: Probability of stroke (0-1)
        - risk_level: Low/Medium/High based on probability
        - message: Human-readable interpretation
    """
    try:
        # Prepare input features in correct order
        input_features = []
        input_dict = input_data.model_dump()
        
        for feature in feature_names:
            value = input_dict.get(feature)
            
            # Handle categorical encoding
            if feature in encoders:
                mapping = encoders[feature]['mapping']
                encoded_value = mapping.get(str(value), 0)
                input_features.append(encoded_value)
            else:
                # Numerical feature
                input_features.append(float(value) if value is not None else 0.0)
        
        # Convert to numpy array and reshape for prediction
        X = np.array([input_features])
        
        # Make prediction
        prediction = int(model.predict(X)[0])
        probability = float(model.predict_proba(X)[0][1])  # Probability of stroke (class 1)
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.6:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        # Generate message
        if prediction == 1:
            message = f"High stroke risk detected ({probability*100:.1f}% probability). Please consult a doctor immediately."
        else:
            message = f"Low stroke risk ({probability*100:.1f}% probability). Continue healthy lifestyle practices."
        
        return StrokeOutput(
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            message=message
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
