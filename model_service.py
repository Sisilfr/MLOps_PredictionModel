"""Shared model loading and inference service for Case A Fraud Detection."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn  # noqa: F401 - required for unpickling sklearn transformers

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "model" / "fraud_detector_lgbm.joblib"


def _compute_file_version(file_path: Path) -> str:
    """Return the first 12 hex characters of the model file's SHA-256 hash."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:12]


class FraudModelService:
    """Loads the exported joblib bundle and runs Case A fraud inference."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        bundle: dict[str, Any] = joblib.load(self.model_path)
        self.model = bundle["model"]
        self.encoder = bundle["encoder"]
        self.categorical_cols: list[str] = list(bundle["categorical_cols"])
        self.feature_cols: list[str] = list(bundle["feature_cols"])
        self.threshold: float = float(bundle["threshold"])

        selected_name = str(bundle.get("selected_model_name", "lgbm")).lower()
        default_model_name = "fraud-lgbm" if "lgbm" in selected_name else f"fraud-{selected_name}"
        self.model_name: str = os.getenv("MODEL_NAME", default_model_name)
        self.model_version: str = os.getenv("MODEL_VERSION", _compute_file_version(self.model_path))

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Run inference on a single feature dictionary and return Case A response."""
        missing = [col for col in self.feature_cols if col not in payload]
        if missing:
            raise ValueError(f"Missing required features: {missing}")

        row = {col: payload[col] for col in self.feature_cols}
        df = pd.DataFrame([row], columns=self.feature_cols)

        if self.categorical_cols:
            df[self.categorical_cols] = self.encoder.transform(df[self.categorical_cols])

        fraud_score = float(self.model.predict_proba(df)[0, 1])
        is_fraud = bool(fraud_score >= self.threshold)

        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "fraud_score": fraud_score,
            "is_fraud": is_fraud,
            "threshold": self.threshold,
        }
