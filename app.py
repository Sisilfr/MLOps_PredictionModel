"""FastAPI backend service for Bank Fraud Detection (Case A)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from model_service import FraudModelService

load_dotenv()

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise RuntimeError("API_KEY environment variable is not set. Copy .env.example to .env and set API_KEY.")
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)

model_service: FraudModelService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global model_service
    model_service = FraudModelService()
    yield


app = FastAPI(
    title="Bank Fraud Detection API (Case A)",
    description=(
        "MLOps Week 3 Assignment - Fraud Detection Backend Service using exported .joblib model. "
        "Authenticate with the `x-api-key` header."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate static security key from x-api-key request header."""
    if not api_key or api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing x-api-key header",
        )
    return api_key


class PredictRequest(BaseModel):
    """Input schema containing all 30 features expected by the fraud model."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "income": 0.3,
                "name_email_similarity": 0.986506310633034,
                "prev_address_months_count": -1,
                "current_address_months_count": 25,
                "customer_age": 40,
                "days_since_request": 0.0067353870811739,
                "intended_balcon_amount": 102.45371092469456,
                "payment_type": "AA",
                "zip_count_4w": 1059,
                "velocity_6h": 13096.035018400871,
                "velocity_24h": 7850.955007125409,
                "velocity_4w": 6742.080561007602,
                "bank_branch_count_8w": 5,
                "date_of_birth_distinct_emails_4w": 5,
                "employment_status": "CB",
                "credit_risk_score": 163,
                "email_is_free": 1,
                "housing_status": "BC",
                "phone_home_valid": 0,
                "phone_mobile_valid": 1,
                "bank_months_count": 9,
                "has_other_cards": 0,
                "proposed_credit_limit": 1500.0,
                "foreign_request": 0,
                "source": "INTERNET",
                "session_length_in_minutes": 16.224843433978073,
                "device_os": "linux",
                "keep_alive_session": 1,
                "device_distinct_emails_8w": 1,
                "device_fraud_count": 0,
            }
        }
    )

    income: float = Field(..., description="Applicant income decile")
    name_email_similarity: float
    prev_address_months_count: int
    current_address_months_count: int
    customer_age: int
    days_since_request: float
    intended_balcon_amount: float
    payment_type: Literal["AA", "AB", "AC", "AD", "AE"]
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    employment_status: Literal["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
    credit_risk_score: int
    email_is_free: int
    housing_status: Literal["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
    phone_home_valid: int
    phone_mobile_valid: int
    bank_months_count: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    source: Literal["INTERNET", "TELEAPP"]
    session_length_in_minutes: float
    device_os: Literal["linux", "macintosh", "other", "windows", "x11"]
    keep_alive_session: int
    device_distinct_emails_8w: int
    device_fraud_count: int


class PredictResponse(BaseModel):
    """Case A prediction response schema."""

    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(
    payload: PredictRequest,
    _: str = Depends(verify_api_key),
) -> PredictResponse:
    """Predict bank account fraud probability for a single application."""
    if model_service is None:
        raise HTTPException(status_code=503, detail="Model service is not initialized")

    result = model_service.predict(payload.model_dump())
    return PredictResponse(**result)
