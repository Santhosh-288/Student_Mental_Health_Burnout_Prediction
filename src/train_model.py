"""
Train a Random Forest classifier for student burnout level prediction.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from sklearn.ensemble import RandomForestClassifier
from typing import Any

from src.data_preprocessing import run_preprocessing
from src.utils import MODEL_PATH, ensure_directories, setup_logging

logger = setup_logging(__name__)


def build_model() -> RandomForestClassifier:
    """
    Create a Random Forest classifier with sensible default hyperparameters.

    Returns
    -------
    RandomForestClassifier
        Untrained classifier instance.
    """
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def train_model(
    X_train: Any = None,
    y_train: Any = None,
    run_preprocess: bool = True,
) -> RandomForestClassifier:
    """
    Train the burnout prediction model.

    Parameters
    ----------
    X_train : array-like, optional
        Training features. If None, preprocessing is executed.
    y_train : array-like, optional
        Training labels.
    run_preprocess : bool
        Whether to run preprocessing when arrays are not supplied.

    Returns
    -------
    RandomForestClassifier
        Trained model.
    """
    ensure_directories()

    if X_train is None or y_train is None:
        if not run_preprocess:
            raise ValueError("Training arrays not provided and preprocessing disabled.")
        logger.info("Running preprocessing before training...")
        data = run_preprocessing()
        X_train = data["X_train"]
        y_train = data["y_train"]

    model = build_model()
    logger.info("Training RandomForestClassifier on %d samples...", len(X_train))
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    return model


if __name__ == "__main__":
    train_model()
