from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

#Formulir sesuai dengan cara model proses data
class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

#=====Set up
app = FastAPI()

model = joblib.load("model_churn.joblib")
scaler = joblib.load("scaler.joblib")
colums = joblib.load("columns.joblib")

#==== buat pintu nya untuk di test
@app.get("/")
def home():
    return{"pesan":"API sudah menyala"}

@app.post("/predict")
def predict(data : Customer):
    # --- TERIMA: ubah paket JSON jadi tabel 1 baris ---
    df = pd.DataFrame([data.model_dump()])

    # --- PROSES (rapiin biar sama kayak waktu training) ---
    df = pd.get_dummies(df, dtype=int)                 # teks -> angka 0/1
    df = df.reindex(columns=colums, fill_value=0)     # samain kolom & urutan; yg kurang = 0
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    df[num_cols] = scaler.transform(df[num_cols])      # skala angka pakai penggaris yg sama

    # --- PREDICT: otak nebak ---
    pred = model.predict(df)[0]

    # --- OUTPUT: balikin jawaban ---
    return {"churn": "Yes" if pred == 1 else "No"}