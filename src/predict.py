"""
Inference utilities for predicting student burnout level from user inputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as script: python src/predict.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from typing import Any

from src.utils import (
    CATEGORICAL_COLUMNS,
    ENCODERS_PATH,
    FEATURE_COLUMNS_PATH,
    MODEL_PATH,
    NUMERICAL_COLUMNS,
    SCALER_PATH,
    TARGET_COLUMN,
    setup_logging,
)

logger = setup_logging(__name__)


class BurnoutPredictor:
    """
    Wrapper class for loading artifacts and making burnout predictions.
    """

    def __init__(self) -> None:
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.encoders: dict = joblib.load(ENCODERS_PATH)
        self.feature_columns: list[str] = joblib.load(FEATURE_COLUMNS_PATH)
        self.class_names: list[str] = list(self.encoders[TARGET_COLUMN].classes_)
        logger.info("Loaded model and preprocessing artifacts.")

    def preprocess_input(self, input_data: dict[str, Any]) -> np.ndarray:
        """
        Transform raw user input into a model-ready feature vector.

        Parameters
        ----------
        input_data : dict
            Dictionary of feature names and values (same keys as training columns
            except ``student_id`` and ``burnout_level``).

        Returns
        -------
        np.ndarray
            Scaled feature array shaped (1, n_features).
        """
        row = {column: input_data[column] for column in self.feature_columns if column in input_data}

        for column in CATEGORICAL_COLUMNS:
            if column in row:
                encoder = self.encoders[column]
                value = str(row[column])
                if value not in encoder.classes_:
                    value = encoder.classes_[0]
                row[column] = encoder.transform([value])[0]

        feature_df = pd.DataFrame([row], columns=self.feature_columns)

        for column in NUMERICAL_COLUMNS:
            feature_df[column] = pd.to_numeric(feature_df[column], errors="coerce")

        feature_df[NUMERICAL_COLUMNS] = self.scaler.transform(feature_df[NUMERICAL_COLUMNS])

        return feature_df.values

    def predict(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """
        Predict burnout level and return label with confidence scores.

        Parameters
        ----------
        input_data : dict
            Raw feature dictionary from the user interface.

        Returns
        -------
        dict
            Prediction result with label, confidence, and per-class probabilities.
        """
        features = self.preprocess_input(input_data)
        probabilities = self.model.predict_proba(features)[0]
        predicted_index = int(np.argmax(probabilities))
        predicted_label = self.class_names[predicted_index]
        confidence = float(probabilities[predicted_index] * 100)

        result = {
            "burnout_level": predicted_label,
            "confidence_percent": round(confidence, 2),
            "probabilities": {
                self.class_names[i]: round(float(probabilities[i] * 100), 2)
                for i in range(len(self.class_names))
            },
        }

        logger.info(
            "Prediction: %s (%.2f%% confidence)",
            result["burnout_level"],
            result["confidence_percent"],
        )
        return result


def predict_burnout(input_data: dict[str, Any]) -> dict[str, Any]:
    """
    Convenience function for one-off predictions.

    Parameters
    ----------
    input_data : dict
        Feature dictionary.

    Returns
    -------
    dict
        Prediction output from ``BurnoutPredictor``.
    """
    predictor = BurnoutPredictor()
    return predictor.predict(input_data)


if __name__ == "__main__":
    sample_input = {
        "age": 20,
        "gender": "Female",
        "course": "BTech",
        "year": "2nd",
        "daily_study_hours": 6.0,
        "daily_sleep_hours": 7.0,
        "screen_time_hours": 4.0,
        "stress_level": "Medium",
        "anxiety_score": 5.0,
        "depression_score": 4.0,
        "academic_pressure_score": 6.0,
        "financial_stress_score": 4.0,
        "social_support_score": 7.0,
        "physical_activity_hours": 1.5,
        "sleep_quality": "Good",
        "attendance_percentage": 85.0,
        "cgpa": 7.5,
        "internet_quality": "Good",
    }
    print(predict_burnout(sample_input))
