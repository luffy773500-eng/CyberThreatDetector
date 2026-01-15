from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
from fastapi.middleware.cors import CORSMiddleware

# Initialize App
app = FastAPI()

# Enable CORS (Allows your website to talk to this server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model and tools
model = joblib.load('cyber_model.pkl')
scaler = joblib.load('scaler.pkl')
encoders = joblib.load('encoders.pkl')

# Define the data format we expect from the website
class NetworkTraffic(BaseModel):
    dur: float
    proto: str
    service: str
    state: str
    spkts: int
    dpkts: int
    sbytes: int
    dbytes: int
    rate: float
    sttl: int
    dttl: int

@app.post("/predict")
def predict_threat(data: NetworkTraffic):
    # 1. Convert incoming JSON to a DataFrame
    input_data = pd.DataFrame([data.dict()])

    # 2. Process the text columns just like we did in training
    for col, le in encoders.items():
        # Handle unseen labels by defaulting to 0 or a known class
        input_data[col] = input_data[col].astype(str).map(lambda x: le.transform([x])[0] if x in le.classes_ else 0)

    # 3. Scale the numbers
    input_scaled = scaler.transform(input_data)

    # 4. Predict
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1] # Probability of being an attack

    THRESHOLD = 0.70  # Only alert if 70% confident
        
    if probability > THRESHOLD:
            result = "THREAT DETECTED"
    else:
            result = "Normal"
    return {
        "status": result,
        "confidence": f"{probability * 100:.2f}%",
        "details": "This traffic pattern matches known attack signatures." if result == "THREAT DETECTED" else "Traffic appears safe."
    }