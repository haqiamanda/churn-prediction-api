# Telco Customer Churn Prediction API

A machine-learning model that predicts whether a telecom customer is likely to churn, served as a REST API (FastAPI) with an interactive Streamlit demo and a Docker setup.

**Live demo:** https://churn-prediction-api-nezs86trcydnxzanhzprab.streamlit.app

## Overview

Trained on the Telco Customer Churn dataset, this project turns a scikit-learn model into a production-style service: send customer features to the `/predict` endpoint and get back a churn prediction.

## Features

- REST API with FastAPI (`/predict`)
- Streamlit demo UI for non-technical users
- Dockerized for reproducible deployment
- Input validation with Pydantic

## How It Works

`Import` -> `Setup` (load the trained model once at startup) -> `Process` (validate the incoming request with Pydantic and align the raw input to the training schema) -> `Output` (return the churn prediction).

## Tech Stack

Python, scikit-learn, FastAPI, Pydantic, Streamlit, pandas, Docker

## Project Structure

```
main.py             # FastAPI app (/predict)
app.py              # Streamlit demo
model_churn.joblib  # trained model artifact
Dockerfile
requirements.txt
```

Adjust the file names above to match your actual repository.

## Getting Started

```bash
git clone https://github.com/haqiamanda/churn-prediction-api.git
cd churn-prediction-api
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run the API:

```bash
uvicorn main:app --reload
# open http://127.0.0.1:8000/docs to try /predict
```

Or with Docker:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Results

Evaluated on a held-out test set of 1,409 customers. The deployed model is a class-balanced Logistic Regression (`class_weight="balanced"`):

- Accuracy: 75%
- Churn class recall: 0.83 (precision 0.52, F1-score 0.64)
- Non-churn class recall: 0.72

A plain Logistic Regression reached higher raw accuracy (82%) but only 0.60 recall on churners. The balanced version was chosen deliberately: for churn prediction, catching the customers who actually leave (recall) matters more than overall accuracy.

## Key Learnings

- Serving an ML model as an API (model-as-a-service) instead of a static notebook
- Loading the model once at startup for fast responses
- Aligning raw request data to the exact training schema before prediction
- Optimizing for churn recall over raw accuracy, based on the business goal

## Author

**Yusuf Baihaqi Amanda**  
GitHub [@haqiamanda](https://github.com/haqiamanda) - [LinkedIn Yusuf Baihaqi Amanda](https://linkedin.com/in/yusufbaihaqi)
