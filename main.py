from fastapi import FastAPI
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("logistic.pkl")


@app.get("/")
def test():
    return {"message": "API is working"}


@app.post("/predict")
def predict(hours: float):

    data = pd.DataFrame({
        "StudyHours": [hours]
    })

    new_value = model.predict(data)

    if new_value[0] == 1:
        result = "Pass"
    else:
        result = "Fail"

    return {
        "hours": hours,
        "predict": float(new_value[0]),
        "Result": result
    }