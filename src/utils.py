"""
Utility functions and shared constants for the Student Mental Health
Burnout Prediction project.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Final[Path] = PROJECT_ROOT / "data" / "processed"
MODELS_TRAINED_DIR: Final[Path] = PROJECT_ROOT / "models" / "trained"
MODELS_EVAL_DIR: Final[Path] = PROJECT_ROOT / "models" / "evaluation"
REPORTS_FIGURES_DIR: Final[Path] = PROJECT_ROOT / "reports" / "figures"

RAW_DATA_PATH: Final[Path] = DATA_RAW_DIR / "student_mental_health_burnout.csv"
PROCESSED_DATA_PATH: Final[Path] = DATA_PROCESSED_DIR / "processed_data.csv"
MODEL_PATH: Final[Path] = MODELS_TRAINED_DIR / "burnout_model.joblib"
SCALER_PATH: Final[Path] = MODELS_TRAINED_DIR / "scaler.joblib"
ENCODERS_PATH: Final[Path] = MODELS_TRAINED_DIR / "label_encoders.joblib"
FEATURE_COLUMNS_PATH: Final[Path] = MODELS_TRAINED_DIR / "feature_columns.joblib"
METRICS_PATH: Final[Path] = MODELS_EVAL_DIR / "metrics.json"
CONFUSION_MATRIX_PATH: Final[Path] = REPORTS_FIGURES_DIR / "confusion_matrix.png"

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------
EXPECTED_COLUMNS: Final[list[str]] = [
    "student_id",
    "age",
    "gender",
    "course",
    "year",
    "daily_study_hours",
    "daily_sleep_hours",
    "screen_time_hours",
    "stress_level",
    "anxiety_score",
    "depression_score",
    "academic_pressure_score",
    "financial_stress_score",
    "social_support_score",
    "physical_activity_hours",
    "sleep_quality",
    "attendance_percentage",
    "cgpa",
    "internet_quality",
    "burnout_level",
]

CATEGORICAL_COLUMNS: Final[list[str]] = [
    "gender",
    "course",
    "year",
    "stress_level",
    "sleep_quality",
    "internet_quality",
]

NUMERICAL_COLUMNS: Final[list[str]] = [
    "age",
    "daily_study_hours",
    "daily_sleep_hours",
    "screen_time_hours",
    "anxiety_score",
    "depression_score",
    "academic_pressure_score",
    "financial_stress_score",
    "social_support_score",
    "physical_activity_hours",
    "attendance_percentage",
    "cgpa",
]

TARGET_COLUMN: Final[str] = "burnout_level"
DROP_COLUMNS: Final[list[str]] = ["student_id"]

RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.2


def setup_logging(name: str = "burnout_prediction", level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a project logger.

    Parameters
    ----------
    name : str
        Logger name.
    level : int
        Logging level (default: INFO).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_TRAINED_DIR,
        MODELS_EVAL_DIR,
        REPORTS_FIGURES_DIR,
        PROJECT_ROOT / "reports" / "literature",
    ):
        directory.mkdir(parents=True, exist_ok=True)
