"""FastAPI real-time scoring service.  Run: uvicorn app.main:app --reload"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentinelguard.predict import score_transaction

app = FastAPI(title="SentinelGuard API", version="1.0")


class Transaction(BaseModel):
    amount: float = Field(..., ge=0)
    hour: int = Field(..., ge=0, le=23)
    txn_type: str
    merchant_category: str
    country: str
    device_risk_score: float = Field(..., ge=0, le=1)
    ip_risk_score: float = Field(..., ge=0, le=1)
    is_new_device: int = Field(..., ge=0, le=1)
    txn_count_24h: int = Field(..., ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
def score(txn: Transaction):
    try:
        return score_transaction(txn.model_dump())
    except FileNotFoundError:
        raise HTTPException(503, "Model not trained. Run: python -m sentinelguard.train")
