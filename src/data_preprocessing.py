"""
Data loading, cleaning, encoding, scaling, and train/test splitting
for the Student Mental Health Burnout Prediction pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Any

from src.utils import (
    CATEGORICAL_COLUMNS,
    DROP_COLUMNS,
    ENCODERS_PATH,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS_PATH,
    MODELS_TRAINED_DIR,
    NUMERICAL_COLUMNS,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    RANDOM_STATE,
    SCALER_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    ensure_directories,
    setup_logging,
)

logger = setup_logging(__name__)


def load_raw_data(file_path: str | None = None) -> pd.DataFrame:
    """
    Load the raw CSV dataset and normalize its structure.

    Handles datasets where all values are stored in a single comma-separated
    column without headers.

    Parameters
    ----------
    file_path : str, optional
        Path to the raw CSV file. Defaults to ``data/raw/student_mental_health_burnout.csv``.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe with expected column names and dtypes.
    """
    path = RAW_DATA_PATH if file_path is None else file_path
    logger.info("Loading raw data from %s", path)

    df = pd.read_csv(path, low_memory=False)
    df = _split_single_column_if_needed(df)
    df = _assign_column_names(df)
    df = _convert_dtypes(df)
    df = _handle_missing_values(df)

    logger.info("Loaded %d rows and %d columns.", len(df), len(df.columns))
    return df


def _split_single_column_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Split a single merged column into multiple columns when required.

    Some CSV exports store every field inside one quoted column separated by
    commas, with the header row embedded in the column name.
    """
    if len(df.columns) != 1:
        return df

    column_name = str(df.columns[0]).strip()
    header_parts = [part.strip().lower() for part in column_name.split(",")]

    logger.warning(
        "Detected single-column CSV. Splitting into %d columns.",
        len(EXPECTED_COLUMNS),
    )

    split_df = df.iloc[:, 0].astype(str).str.split(",", expand=True)
    if split_df.shape[1] != len(EXPECTED_COLUMNS):
        raise ValueError(
            f"Expected {len(EXPECTED_COLUMNS)} columns after split, "
            f"but found {split_df.shape[1]}."
        )

    # When the column name itself contains the header, all rows are data
    if header_parts == [col.lower() for col in EXPECTED_COLUMNS]:
        split_df.columns = EXPECTED_COLUMNS
        return split_df

    # Otherwise treat the first row as header and drop it
    split_df.columns = split_df.iloc[0].str.strip().str.lower()
    split_df = split_df.iloc[1:].reset_index(drop=True)
    split_df.columns = EXPECTED_COLUMNS
    return split_df


def _assign_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Assign standard column names when the CSV has no header row."""
    if list(df.columns) == list(range(len(df.columns))):
        logger.warning("No header detected. Assigning standard column names.")
        if len(df.columns) != len(EXPECTED_COLUMNS):
            raise ValueError(
                f"Column count mismatch: expected {len(EXPECTED_COLUMNS)}, "
                f"found {len(df.columns)}."
            )
        df.columns = EXPECTED_COLUMNS
        return df

    # Normalize column names (strip whitespace, lowercase)
    df.columns = [str(col).strip().lower() for col in df.columns]

    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    return df[EXPECTED_COLUMNS].copy()


def _convert_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numerical columns to appropriate numeric dtypes."""
    for column in NUMERICAL_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS + [TARGET_COLUMN]:
        df[column] = df[column].astype(str).str.strip()

    # Year may appear as float after conversion; keep as categorical string
    df["year"] = df["year"].astype(str).str.replace(r"\.0$", "", regex=True)

    return df


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values using domain-appropriate strategies.

    Numerical columns: median imputation.
    Categorical columns: mode imputation.
    """
    missing_before = int(df.isnull().sum().sum())
    if missing_before == 0:
        logger.info("No missing values detected.")
        return df

    logger.info("Handling %d missing values.", missing_before)

    for column in NUMERICAL_COLUMNS:
        if df[column].isnull().any():
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)
            logger.debug("Filled missing '%s' with median %.4f.", column, median_value)

    for column in CATEGORICAL_COLUMNS + [TARGET_COLUMN]:
        if df[column].isnull().any():
            mode_value = df[column].mode(dropna=True)[0]
            df[column] = df[column].fillna(mode_value)
            logger.debug("Filled missing '%s' with mode '%s'.", column, mode_value)

    return df


def encode_features(
    df: pd.DataFrame,
    fit: bool = True,
    encoders: dict[str, LabelEncoder] | None = None,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Label-encode categorical features and the target column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    fit : bool
        Whether to fit new encoders (True for training, False for inference).
    encoders : dict, optional
        Pre-fitted encoders for inference.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, LabelEncoder]]
        Encoded dataframe and encoder dictionary.
    """
    encoded_df = df.copy()
    if encoders is None:
        encoders = {}

    columns_to_encode = CATEGORICAL_COLUMNS + [TARGET_COLUMN]

    for column in columns_to_encode:
        if fit:
            encoder = LabelEncoder()
            encoded_df[column] = encoder.fit_transform(encoded_df[column].astype(str))
            encoders[column] = encoder
            logger.debug("Fitted encoder for '%s' with classes: %s", column, list(encoder.classes_))
        else:
            encoder = encoders[column]
            encoded_df[column] = _transform_with_unknown_handling(
                encoded_df[column].astype(str), encoder
            )

    return encoded_df, encoders


def _transform_with_unknown_handling(values: pd.Series, encoder: LabelEncoder) -> np.ndarray:
    """
    Transform categorical values, mapping unknown labels to the most frequent class.
    """
    known_classes = set(encoder.classes_)
    fallback = encoder.classes_[0]
    mapped = values.apply(lambda value: value if value in known_classes else fallback)
    return encoder.transform(mapped)


def prepare_training_data(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, dict[str, LabelEncoder], list[str]]:
    """
    Encode, scale, and split data for model training.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, scaler, encoders, feature_columns
    """
    encoded_df, encoders = encode_features(df, fit=True)

    feature_columns = [col for col in encoded_df.columns if col not in DROP_COLUMNS + [TARGET_COLUMN]]
    X = encoded_df[feature_columns].copy()
    y = encoded_df[TARGET_COLUMN].copy()

    scaler = StandardScaler()
    X[NUMERICAL_COLUMNS] = scaler.fit_transform(X[NUMERICAL_COLUMNS])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info(
        "Train/test split complete: train=%d, test=%d, features=%d",
        len(X_train),
        len(X_test),
        len(feature_columns),
    )

    return (
        X_train.values,
        X_test.values,
        y_train.values,
        y_test.values,
        scaler,
        encoders,
        feature_columns,
    )


def save_preprocessing_artifacts(
    scaler: StandardScaler,
    encoders: dict[str, LabelEncoder],
    feature_columns: list[str],
    processed_df: pd.DataFrame | None = None,
) -> None:
    """Persist scaler, encoders, feature order, and optional processed dataset."""
    ensure_directories()

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoders, ENCODERS_PATH)
    joblib.dump(feature_columns, FEATURE_COLUMNS_PATH)

    if processed_df is not None:
        processed_df.to_csv(PROCESSED_DATA_PATH, index=False)
        logger.info("Saved processed dataset to %s", PROCESSED_DATA_PATH)

    logger.info("Saved preprocessing artifacts to %s", MODELS_TRAINED_DIR)


def run_preprocessing() -> dict[str, Any]:
    """
    Execute the full preprocessing pipeline.

    Returns
    -------
    dict
        Dictionary containing train/test arrays and artifact paths.
    """
    ensure_directories()
    raw_df = load_raw_data()
    X_train, X_test, y_train, y_test, scaler, encoders, feature_columns = prepare_training_data(raw_df)

    # Save a sample of encoded (pre-scale) data for reference
    encoded_df, _ = encode_features(raw_df, fit=False, encoders=encoders)
    save_preprocessing_artifacts(scaler, encoders, feature_columns, encoded_df)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "encoders": encoders,
        "feature_columns": feature_columns,
    }


if __name__ == "__main__":
    run_preprocessing()
