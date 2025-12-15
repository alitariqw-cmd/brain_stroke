# Brain Stroke Prediction API

FastAPI backend for brain stroke risk prediction using Balanced Bagging Classifier.

## Model Performance
- **Accuracy**: 77.53%
- **Sensitivity**: 78%
- **AUC**: 0.844

## API Endpoints

### `GET /`
Health check and API information

### `POST /predict`
Predict stroke risk based on patient data

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "prediction": 1,
  "probability": 0.852,
  "risk_level": "High",
  "message": "High stroke risk detected (85.2% probability). Please consult a doctor immediately."
}
```

### `GET /health`
Check if model is loaded and ready

### `GET /model-info`
Get model information and performance metrics

## Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run server
python main.py
# or
uvicorn main:app --reload
```

## Deploy to Render

1. Push this folder to GitHub
2. Create new Web Service on Render
3. Connect GitHub repository
4. Render will auto-detect Python and use:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

## Required Files
- `stroke_model.pkl` - Trained model
- `label_encoders.json` - Categorical feature encodings
- `feature_names.json` - Feature order
- `model_info.json` - Model performance metrics
