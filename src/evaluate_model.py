"""
Evaluate the trained burnout prediction model and save performance metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_preprocessing import run_preprocessing
from src.utils import (
    CONFUSION_MATRIX_PATH,
    ENCODERS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    REPORTS_FIGURES_DIR,
    TARGET_COLUMN,
    ensure_directories,
    setup_logging,
)

logger = setup_logging(__name__)


def load_artifacts() -> tuple:
    """Load trained model, encoders, and test data."""
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    return model, encoders


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]) -> dict:
    """
    Compute classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth labels (encoded).
    y_pred : np.ndarray
        Predicted labels (encoded).
    class_names : list[str]
        Human-readable class names.

    Returns
    -------
    dict
        Dictionary of evaluation metrics.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: str | None = None,
) -> str:
    """
    Generate and save a confusion matrix heatmap.

    Returns
    -------
    str
        Path to the saved figure.
    """
    ensure_directories()
    path = output_path or str(CONFUSION_MATRIX_PATH)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix – Burnout Level Prediction")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

    logger.info("Confusion matrix saved to %s", path)
    return path


def evaluate_model(
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    run_preprocess: bool = True,
) -> dict:
    """
    Evaluate the saved model on the test set.

    Parameters
    ----------
    X_test : np.ndarray, optional
        Test features.
    y_test : np.ndarray, optional
        Test labels.
    run_preprocess : bool
        Whether to run preprocessing when test data is not supplied.

    Returns
    -------
    dict
        Evaluation metrics dictionary.
    """
    ensure_directories()

    if X_test is None or y_test is None:
        if not run_preprocess:
            raise ValueError("Test arrays not provided and preprocessing disabled.")
        logger.info("Running preprocessing to obtain test split...")
        data = run_preprocessing()
        X_test = data["X_test"]
        y_test = data["y_test"]

    model, encoders = load_artifacts()
    y_pred = model.predict(X_test)

    class_names = list(encoders[TARGET_COLUMN].classes_)
    metrics = compute_metrics(y_test, y_pred, class_names)

    plot_confusion_matrix(y_test, y_pred, class_names)

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(
            {key: value for key, value in metrics.items() if key != "classification_report"},
            file,
            indent=2,
        )

    logger.info("Evaluation metrics saved to %s", METRICS_PATH)
    logger.info("\n%s", metrics["classification_report"])
    logger.info("Accuracy: %.4f | F1 (macro): %.4f", metrics["accuracy"], metrics["f1_macro"])

    return metrics


if __name__ == "__main__":
    evaluate_model()
