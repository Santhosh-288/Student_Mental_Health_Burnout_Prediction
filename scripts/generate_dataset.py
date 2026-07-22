"""
Generate a synthetic student mental health burnout dataset for pipeline testing.

This script creates a CSV matching the expected schema with realistic correlations
between features and burnout level. Run only if the raw dataset is not available:

    python scripts/generate_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import EXPECTED_COLUMNS, RAW_DATA_PATH, RANDOM_STATE, ensure_directories

N_ROWS = 150_000


def generate_dataset(n_rows: int = N_ROWS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Generate synthetic student burnout data with correlated features."""
    rng = np.random.default_rng(seed)

    genders = ["Male", "Female", "Other"]
    courses = ["Engineering", "Medicine", "Arts", "Science", "Commerce", "Law"]
    years = ["1", "2", "3", "4"]
    stress_levels = ["Low", "Medium", "High"]
    sleep_qualities = ["Poor", "Fair", "Good", "Excellent"]
    internet_qualities = ["Poor", "Fair", "Good", "Excellent"]
    burnout_levels = ["Low", "Medium", "High"]

    df = pd.DataFrame(
        {
            "student_id": [f"STU{i:06d}" for i in range(1, n_rows + 1)],
            "age": rng.integers(17, 26, size=n_rows),
            "gender": rng.choice(genders, size=n_rows, p=[0.48, 0.48, 0.04]),
            "course": rng.choice(courses, size=n_rows),
            "year": rng.choice(years, size=n_rows, p=[0.28, 0.27, 0.25, 0.20]),
            "daily_study_hours": np.clip(rng.normal(5.5, 2.0, n_rows), 1, 12).round(1),
            "daily_sleep_hours": np.clip(rng.normal(6.5, 1.5, n_rows), 3, 10).round(1),
            "screen_time_hours": np.clip(rng.normal(5.0, 2.5, n_rows), 0.5, 14).round(1),
            "stress_level": rng.choice(stress_levels, size=n_rows, p=[0.25, 0.45, 0.30]),
            "anxiety_score": np.clip(rng.normal(50, 20, n_rows), 0, 100).round(1),
            "depression_score": np.clip(rng.normal(45, 18, n_rows), 0, 100).round(1),
            "academic_pressure_score": np.clip(rng.normal(55, 18, n_rows), 0, 100).round(1),
            "financial_stress_score": np.clip(rng.normal(40, 20, n_rows), 0, 100).round(1),
            "social_support_score": np.clip(rng.normal(60, 18, n_rows), 0, 100).round(1),
            "physical_activity_hours": np.clip(rng.normal(2.0, 1.5, n_rows), 0, 8).round(1),
            "sleep_quality": rng.choice(sleep_qualities, size=n_rows, p=[0.15, 0.25, 0.40, 0.20]),
            "attendance_percentage": np.clip(rng.normal(80, 12, n_rows), 40, 100).round(1),
            "cgpa": np.clip(rng.normal(7.0, 1.2, n_rows), 4.0, 10.0).round(2),
            "internet_quality": rng.choice(internet_qualities, size=n_rows, p=[0.10, 0.20, 0.45, 0.25]),
        }
    )

    # Derive burnout level from a weighted risk score for realistic labels
    sleep_map = {"Poor": 1.0, "Fair": 0.6, "Good": 0.3, "Excellent": 0.1}
    stress_map = {"Low": 0.2, "Medium": 0.6, "High": 1.0}

    risk = (
        df["anxiety_score"] * 0.20
        + df["depression_score"] * 0.20
        + df["academic_pressure_score"] * 0.15
        + df["financial_stress_score"] * 0.10
        - df["social_support_score"] * 0.10
        + df["stress_level"].map(stress_map) * 25
        + df["sleep_quality"].map(sleep_map) * 15
        - df["daily_sleep_hours"] * 2
        + df["screen_time_hours"] * 1.5
        - df["physical_activity_hours"] * 3
        - df["cgpa"] * 2
        + rng.normal(0, 8, n_rows)
    )

    df["burnout_level"] = pd.cut(
        risk,
        bins=[-np.inf, 35, 55, np.inf],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    return df[EXPECTED_COLUMNS]


def main() -> None:
    ensure_directories()
    print(f"Generating {N_ROWS:,} rows...")
    df = generate_dataset()
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Dataset saved to {RAW_DATA_PATH}")
    print(df["burnout_level"].value_counts())


if __name__ == "__main__":
    main()
