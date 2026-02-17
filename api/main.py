from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
COL_PATH = os.path.join(BASE_DIR, "models", "columns.pkl")

model = joblib.load(MODEL_PATH)
columns = joblib.load(COL_PATH)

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
