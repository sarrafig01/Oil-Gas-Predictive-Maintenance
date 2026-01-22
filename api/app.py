from fastapi import FastAPI
import numpy as np

app = FastAPI()

@app.post("/predict")
def predict_failure(data: dict):
    features = np.array([[data["temperature"], data["pressure"], data["vibration"]]])
    return {"status": "API ready for deployment"}
