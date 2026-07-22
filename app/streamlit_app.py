"""
Streamlit web application for Student Mental Health Burnout Prediction.

Run with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on the Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import (  # noqa: E402
    render_feature_radar,
    render_lifestyle_summary,
    render_prediction_gauge,
    render_probability_bar,
)
from src.predict import BurnoutPredictor  # noqa: E402
from src.utils import MODEL_PATH, NUMERICAL_COLUMNS  # noqa: E402

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Burnout Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached resource loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_predictor() -> BurnoutPredictor:
    """Load and cache the burnout predictor (model + artifacts)."""
    return BurnoutPredictor()


def get_categorical_options(predictor: BurnoutPredictor) -> dict[str, list[str]]:
    """Extract valid categorical options from fitted label encoders."""
    from src.utils import CATEGORICAL_COLUMNS

    return {
        column: list(predictor.encoders[column].classes_)
        for column in CATEGORICAL_COLUMNS
    }


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    """Render the Streamlit dashboard."""
    st.title("🎓 Student Mental Health Burnout Prediction")
    st.markdown(
        "Enter student lifestyle and academic details below to predict "
        "**burnout risk** (Low / Medium / High) using a trained Random Forest model."
    )

    if not MODEL_PATH.exists():
        st.error(
            "Trained model not found. Please run the training pipeline first:\n\n"
            "```bash\npython run.py --train\n```"
        )
        st.stop()

    predictor = load_predictor()
    options = get_categorical_options(predictor)

    # ---- Sidebar: user inputs ----
    st.sidebar.header("Student Information")

    age = st.sidebar.slider("Age", min_value=17, max_value=30, value=20)
    gender = st.sidebar.selectbox("Gender", options["gender"])
    course = st.sidebar.selectbox("Course", options["course"])
    year = st.sidebar.selectbox("Year of Study", options["year"])

    st.sidebar.subheader("Academic Details")
    daily_study_hours = st.sidebar.slider("Daily Study Hours", 0.0, 12.0, 6.0, 0.5)
    cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.0, 0.1)
    attendance_percentage = st.sidebar.slider("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
    academic_pressure_score = st.sidebar.slider("Academic Pressure Score", 1.0, 10.0, 5.0, 1.0)

    st.sidebar.subheader("Mental Health Indicators")
    stress_level = st.sidebar.selectbox("Stress Level", options["stress_level"])
    anxiety_score = st.sidebar.slider("Anxiety Score", 1.0, 10.0, 5.0, 1.0)
    depression_score = st.sidebar.slider("Depression Score", 1.0, 10.0, 5.0, 1.0)
    financial_stress_score = st.sidebar.slider("Financial Stress Score", 1.0, 10.0, 5.0, 1.0)
    social_support_score = st.sidebar.slider("Social Support Score", 1.0, 10.0, 5.0, 1.0)

    st.sidebar.subheader("Lifestyle")
    daily_sleep_hours = st.sidebar.slider("Daily Sleep Hours", 3.0, 12.0, 7.0, 0.5)
    sleep_quality = st.sidebar.selectbox("Sleep Quality", options["sleep_quality"])
    screen_time_hours = st.sidebar.slider("Screen Time (hours/day)", 0.0, 16.0, 5.0, 0.5)
    physical_activity_hours = st.sidebar.slider("Physical Activity (hours/week)", 0.0, 10.0, 2.0, 0.5)
    internet_quality = st.sidebar.selectbox("Internet Quality", options["internet_quality"])

    predict_button = st.sidebar.button("🔮 Predict Burnout Level", type="primary", use_container_width=True)

    # ---- Main content area ----
    input_data = {
        "age": age,
        "gender": gender,
        "course": course,
        "year": year,
        "daily_study_hours": daily_study_hours,
        "daily_sleep_hours": daily_sleep_hours,
        "screen_time_hours": screen_time_hours,
        "stress_level": stress_level,
        "anxiety_score": anxiety_score,
        "depression_score": depression_score,
        "academic_pressure_score": academic_pressure_score,
        "financial_stress_score": financial_stress_score,
        "social_support_score": social_support_score,
        "physical_activity_hours": physical_activity_hours,
        "sleep_quality": sleep_quality,
        "attendance_percentage": attendance_percentage,
        "cgpa": cgpa,
        "internet_quality": internet_quality,
    }

    if predict_button:
        result = predictor.predict(input_data)
        burnout = result["burnout_level"]
        confidence = result["confidence_percent"]

        # Result banner
        color_emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(burnout, "⚪")
        st.success(f"{color_emoji} **Predicted Burnout Level: {burnout}**")

        col_left, col_right = st.columns([1, 1])

        with col_left:
            render_prediction_gauge(confidence, burnout)
            render_probability_bar(result["probabilities"])

        with col_right:
            render_lifestyle_summary(input_data)
            radar_features = [
                "anxiety_score",
                "depression_score",
                "academic_pressure_score",
                "financial_stress_score",
                "social_support_score",
                "daily_sleep_hours",
            ]
            render_feature_radar(input_data, radar_features)

        # Recommendations based on prediction
        st.subheader("Recommendations")
        if burnout == "High":
            st.warning(
                "High burnout risk detected. Consider reaching out to campus counseling services, "
                "reducing study load, improving sleep hygiene, and increasing social support."
            )
        elif burnout == "Medium":
            st.info(
                "Moderate burnout risk. Monitor stress levels, maintain regular sleep schedules, "
                "and engage in physical activity to prevent escalation."
            )
        else:
            st.success(
                "Low burnout risk. Continue maintaining a healthy balance between academics, "
                "rest, and social activities."
            )
    else:
        st.info("Adjust the inputs in the sidebar and click **Predict Burnout Level** to see results.")

        with st.expander("About this project"):
            st.markdown(
                """
                This mini-project uses a **Random Forest Classifier** trained on student mental
                health and lifestyle data to predict burnout levels.

                **Features used:** age, gender, course, academic year, study/sleep/screen time,
                stress indicators, mental health scores, lifestyle factors, and academic performance.

                **Model metrics** are saved in `models/evaluation/metrics.json` after training.

                > ⚠️ This tool is for educational purposes only and is not a substitute for
                > professional mental health advice.
                """
            )


if __name__ == "__main__":
    main()
