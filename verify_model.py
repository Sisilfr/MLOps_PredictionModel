"""Verification script for the exported .joblib model inference (Case A)."""

from __future__ import annotations

import json

from model_service import FraudModelService

SAMPLE_INPUT = {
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


def main() -> None:
    service = FraudModelService()
    print(f"Loaded model from: {service.model_path}")
    print(f"Expected sum of features: {len(service.feature_cols)}")
    print(f"Provided input features: {len(SAMPLE_INPUT)}")

    result = service.predict(SAMPLE_INPUT)
    print("\nInference Output (Case A):")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
