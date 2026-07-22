"""
Main entry point for the Student Mental Health Burnout Prediction project.

Usage:
    python run.py                  # Full pipeline (preprocess + train + evaluate)
    python run.py --preprocess     # Preprocessing only
    python run.py --train          # Train model (runs preprocessing if needed)
    python run.py --evaluate       # Evaluate saved model
    python run.py --app            # Launch Streamlit dashboard
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import run_preprocessing  # noqa: E402
from src.evaluate_model import evaluate_model  # noqa: E402
from src.train_model import train_model  # noqa: E402
from src.utils import RAW_DATA_PATH, ensure_directories, setup_logging  # noqa: E402

logger = setup_logging("run")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Student Mental Health Burnout Prediction – ML Pipeline",
    )
    parser.add_argument("--preprocess", action="store_true", help="Run data preprocessing only")
    parser.add_argument("--train", action="store_true", help="Train the Random Forest model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the trained model")
    parser.add_argument("--app", action="store_true", help="Launch the Streamlit web app")
    parser.add_argument("--all", action="store_true", help="Run full pipeline (default if no flags)")
    return parser.parse_args()


def check_dataset() -> None:
    """Verify that the raw dataset exists before running the pipeline."""
    if not RAW_DATA_PATH.exists():
        logger.error(
            "Dataset not found at %s. "
            "Please place 'student_mental_health_burnout.csv' in data/raw/.",
            RAW_DATA_PATH,
        )
        sys.exit(1)


def launch_streamlit() -> None:
    """Start the Streamlit application."""
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    logger.info("Launching Streamlit app...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path)],
        check=True,
    )


def main() -> None:
    """Execute the requested pipeline stage(s)."""
    args = parse_args()
    ensure_directories()
    check_dataset()

    # Default to full pipeline when no specific flag is given
    run_all = args.all or not any([args.preprocess, args.train, args.evaluate, args.app])

    if args.app:
        launch_streamlit()
        return

    data = None

    if args.preprocess or run_all:
        logger.info("=" * 60)
        logger.info("STEP 1: Data Preprocessing")
        logger.info("=" * 60)
        data = run_preprocessing()

    if args.train or run_all:
        logger.info("=" * 60)
        logger.info("STEP 2: Model Training")
        logger.info("=" * 60)
        if data is not None:
            train_model(data["X_train"], data["y_train"], run_preprocess=False)
        else:
            train_model()

    if args.evaluate or run_all:
        logger.info("=" * 60)
        logger.info("STEP 3: Model Evaluation")
        logger.info("=" * 60)
        if data is not None:
            evaluate_model(data["X_test"], data["y_test"], run_preprocess=False)
        else:
            evaluate_model()

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("Launch the app with: python run.py --app")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
