from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

app=FastAPI(title="Bank Marketing Term Deposit Scoring", version="1.0.0")
bundle=None
@app.on_event("startup")
def load_artifact():
    global bundle
    path=Path("artifacts/model.joblib")
    if path.exists(): bundle=joblib.load(path)

class Customer(BaseModel):
    model_config=ConfigDict(extra="forbid")
    age: int=Field(ge=18, le=100)
    job: str
    marital: str
    education: str
    default: str
    balance: float
    housing: str
    loan: str
    contact: str
    day: int=Field(ge=1, le=31)
    month: str
    campaign: int=Field(ge=1)
    pdays: int=Field(ge=-1)
    previous: int=Field(ge=0)
    poutcome: str

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded":bundle is not None}

@app.post("/predict")
def predict(customer: Customer):
    if bundle is None:
        raise HTTPException(status_code=503, detail="Model artifact unavailable; training is required.")
    try:
        row=customer.model_dump()
        x=pd.DataFrame([row], columns=bundle["feature_columns"])
        probability=float(bundle["pipeline"].predict_proba(x)[0,1])
        return {"prediction":"yes" if probability>=bundle["threshold"] else "no",
                "positive_probability":probability, "threshold":bundle["threshold"]}
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Scoring failed safely: {type(e).__name__}")
