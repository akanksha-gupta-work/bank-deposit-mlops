"""FastAPI app that serves the bank term-deposit model."""
import json
import os
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

# Load the full pipeline (preprocessing + Random Forest) once at startup
model = joblib.load("model.joblib")
with open("model_metadata.json") as f:
    metadata = json.load(f)

# Threshold can be overridden with an environment variable (e.g. from a Kubernetes ConfigMap)
THRESHOLD = float(os.getenv("THRESHOLD", metadata["threshold"]))

app = FastAPI(title="Bank Term Deposit Prediction API", version="1.0")


class Customer(BaseModel):
    """One customer: all input columns except duration."""
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    age: int = Field(ge=17, le=100)
    job: Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
                 "retired", "self-employed", "services", "student", "technician",
                 "unemployed", "unknown"]
    marital: Literal["divorced", "married", "single", "unknown"]
    education: Literal["basic.4y", "basic.6y", "basic.9y", "high.school", "illiterate",
                       "professional.course", "university.degree", "unknown"]
    default: Literal["no", "yes", "unknown"]
    housing: Literal["no", "yes", "unknown"]
    loan: Literal["no", "yes", "unknown"]
    contact: Literal["cellular", "telephone"]
    month: Literal["jan", "feb", "mar", "apr", "may", "jun",
                   "jul", "aug", "sep", "oct", "nov", "dec"]
    day_of_week: Literal["mon", "tue", "wed", "thu", "fri"]
    campaign: int = Field(ge=1)
    pdays: int = Field(ge=0, description="999 = not contacted before")
    previous: int = Field(ge=0)
    poutcome: Literal["failure", "nonexistent", "success"]
    emp_var_rate: float = Field(alias="emp.var.rate")
    cons_price_idx: float = Field(alias="cons.price.idx")
    cons_conf_idx: float = Field(alias="cons.conf.idx")
    euribor3m: float
    nr_employed: float = Field(alias="nr.employed")


class Prediction(BaseModel):
    probability_yes: float
    decision: Literal["yes", "no"]
    threshold: float


@app.get("/", include_in_schema=False)
def home():
    """Home page with a form that calls /predict."""
    return FileResponse("home.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    # by_alias=True gives back the original column names (emp.var.rate, ...)
    row = pd.DataFrame([customer.model_dump(by_alias=True)])
    proba = float(model.predict_proba(row)[0, 1])
    return Prediction(
        probability_yes=round(proba, 4),
        decision="yes" if proba >= THRESHOLD else "no",
        threshold=THRESHOLD,
    )