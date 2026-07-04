"""
predict.py
==========
Loads the trained model + preprocessing artifacts and predicts diabetes
risk for new patient data. Used by both app.py (Streamlit UI) and as a
standalone CLI:

    python -m src.predict --json '{"age": 45, "gender": "Female", ...}'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils import (
    ENCODERS_FILENAME,
    FEATURE_NAMES_FILENAME,
    MODEL_FILENAME,
    SAVED_MODELS_DIR,
    SCALER_FILENAME,
    get_logger,
    load_joblib,
    load_json,
)

logger = get_logger(__name__)


class PredictionService:
    """Wraps the saved model + preprocessing artifacts behind a single,
    simple `.predict_one(record)` API.

    Loading is lazy and cached on first use so importing this module is
    cheap (important for a responsive Streamlit app).
    """

    def __init__(self, artifacts_dir: Path = SAVED_MODELS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        self._model = None
        self._scaler = None
        self._label_encoders = None
        self._feature_columns = None

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        if self._model is not None:
            return
        self._model = load_joblib(self.artifacts_dir / MODEL_FILENAME)
        self._scaler = load_joblib(self.artifacts_dir / SCALER_FILENAME)
        self._label_encoders = load_joblib(self.artifacts_dir / ENCODERS_FILENAME)
        self._feature_columns = load_json(self.artifacts_dir / FEATURE_NAMES_FILENAME)

    @property
    def feature_columns(self) -> list:
        self._load()
        return self._feature_columns

    def is_ready(self) -> bool:
        """Check whether trained artifacts exist without raising."""
        try:
            self._load()
            return True
        except FileNotFoundError:
            return False

    # ------------------------------------------------------------------ #
    def _prepare_record(self, record: Dict[str, Any]) -> np.ndarray:
        self._load()
        df = pd.DataFrame([record])

        for col, encoder in self._label_encoders.items():
            if col in df.columns:
                value = str(df.at[0, col])
                if value in encoder.classes_:
                    df[col] = encoder.transform([value])
                else:
                    logger.warning(
                        "Unseen category '%s' for column '%s'; defaulting to 0.",
                        value, col,
                    )
                    df[col] = 0

        missing_cols = [c for c in self._feature_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required fields: {missing_cols}")

        df = df[self._feature_columns].astype(float)
        return self._scaler.transform(df.to_numpy())

    def predict_one(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predict diabetes risk for a single patient record.

        Args:
            record: Dict of raw feature values, e.g.
                {"age": 45, "gender": "Female", "pulse_rate": 72, ...}

        Returns:
            Dict with predicted_class ("Yes"/"No"), probability of the
            positive class, and a confidence score (probability of the
            predicted class itself).
        """
        self._load()
        X = self._prepare_record(record)
        proba = self._model.predict_proba(X)[0]
        pred_idx = int(np.argmax(proba))

        target_encoder = self._label_encoders.get("diabetic")
        if target_encoder is not None:
            predicted_label = target_encoder.inverse_transform([pred_idx])[0]
            positive_idx = list(target_encoder.classes_).index("Yes") \
                if "Yes" in target_encoder.classes_ else 1
        else:
            predicted_label = str(pred_idx)
            positive_idx = 1

        return {
            "predicted_class": str(predicted_label),
            "probability_positive": float(proba[positive_idx]),
            "confidence": float(proba[pred_idx]),
            "raw_probabilities": proba.tolist(),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict diabetes risk for a patient record.")
    parser.add_argument(
        "--json", type=str, required=True,
        help='Patient record as a JSON string, e.g. \'{"age": 45, "gender": "Female", ...}\'',
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    record = json.loads(args.json)
    service = PredictionService()
    result = service.predict_one(record)
    print(json.dumps(result, indent=2))
