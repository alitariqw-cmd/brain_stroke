import requests
import json

# Test local API
BASE_URL = "http://localhost:8000"

def test_health():
    response = requests.get(f"{BASE_URL}/health")
    print("Health Check:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_model_info():
    response = requests.get(f"{BASE_URL}/model-info")
    print("Model Info:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_predict_high_risk():
    """Test with high-risk patient"""
    data = {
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
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print("High Risk Patient Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()

def test_predict_low_risk():
    """Test with low-risk patient"""
    data = {
        "gender": "Female",
        "age": 25,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "No",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 85.0,
        "bmi": 22.0,
        "smoking_status": "never smoked"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=data)
    print("Low Risk Patient Prediction:")
    print(json.dumps(response.json(), indent=2))
    print()

if __name__ == "__main__":
    print("Testing Brain Stroke Prediction API\n")
    print("="*50)
    
    try:
        test_health()
        test_model_info()
        test_predict_high_risk()
        test_predict_low_risk()
        print("✅ All tests passed!")
    except Exception as e:
        print(f"❌ Error: {e}")
