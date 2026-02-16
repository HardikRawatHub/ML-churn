from fastapi import FastAPI
import joblib
import os
import pandas as pd

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
COL_PATH = os.path.join(BASE_DIR, "models", "columns.pkl")

model = joblib.load(MODEL_PATH)
columns = joblib.load(COL_PATH)

@app.get("/")
def home():
    return {"message": "Churn Prediction API is running"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df = pd.get_dummies(df)

    # align columns
    df = df.reindex(columns=columns, fill_value=0)

    pred = model.predict(df)[0]
    return {"churn_prediction": str(pred)}
