"""
Chart components for the Streamlit burnout prediction dashboard.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_prediction_gauge(confidence: float, burnout_level: str) -> None:
    """
    Display a gauge chart showing prediction confidence.

    Parameters
    ----------
    confidence : float
        Confidence percentage (0–100).
    burnout_level : str
        Predicted burnout class label.
    """
    color_map = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
    bar_color = color_map.get(burnout_level, "#3498db")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={"suffix": "%", "font": {"size": 28}},
            title={"text": f"Confidence – {burnout_level} Burnout", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 40], "color": "#ecf0f1"},
                    {"range": [40, 70], "color": "#dfe6e9"},
                    {"range": [70, 100], "color": "#b2bec3"},
                ],
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=50, b=20, l=30, r=30))
    st.plotly_chart(fig, use_container_width=True)


def render_probability_bar(probabilities: dict[str, float]) -> None:
    """
    Display a horizontal bar chart of class probabilities.

    Parameters
    ----------
    probabilities : dict
        Mapping of class label to probability percentage.
    """
    df = pd.DataFrame(
        {"Burnout Level": list(probabilities.keys()), "Probability (%)": list(probabilities.values())}
    )
    color_map = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
    df["Color"] = df["Burnout Level"].map(color_map).fillna("#3498db")

    fig = px.bar(
        df,
        x="Probability (%)",
        y="Burnout Level",
        orientation="h",
        color="Burnout Level",
        color_discrete_map=color_map,
        text="Probability (%)",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        height=250,
        xaxis_range=[0, 100],
        margin=dict(t=20, b=20, l=20, r=40),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_feature_radar(input_data: dict, numerical_keys: list[str]) -> None:
    """
    Display a radar chart comparing key numerical input features.

    Parameters
    ----------
    input_data : dict
        User-provided feature values.
    numerical_keys : list[str]
        Subset of numerical feature names to visualize.
    """
    labels = [key.replace("_", " ").title() for key in numerical_keys]
    values = [float(input_data[key]) for key in numerical_keys]

    # Normalize values to 0–100 scale for comparable visualization
    max_ranges = {
        "age": 30,
        "daily_study_hours": 12,
        "daily_sleep_hours": 10,
        "screen_time_hours": 12,
        "anxiety_score": 10,
        "depression_score": 10,
        "academic_pressure_score": 10,
        "financial_stress_score": 10,
        "social_support_score": 10,
        "physical_activity_hours": 5,
        "attendance_percentage": 100,
        "cgpa": 10,
    }
    normalized = [
        min(100, (values[i] / max_ranges.get(numerical_keys[i], 100)) * 100)
        for i in range(len(values))
    ]
    normalized.append(normalized[0])
    labels.append(labels[0])

    fig = go.Figure(
        data=go.Scatterpolar(
            r=normalized,
            theta=labels,
            fill="toself",
            name="Your Profile",
            line_color="#3498db",
            fillcolor="rgba(52, 152, 219, 0.3)",
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=400,
        title="Student Wellness Profile (Normalized)",
        margin=dict(t=60, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_lifestyle_summary(input_data: dict) -> None:
    """
    Show a compact summary of lifestyle-related inputs.

    Parameters
    ----------
    input_data : dict
        User-provided feature values.
    """
    col1, col2, col3 = st.columns(3)
    col1.metric("Study Hours/Day", f"{input_data['daily_study_hours']:.1f}h")
    col2.metric("Sleep Hours/Day", f"{input_data['daily_sleep_hours']:.1f}h")
    col3.metric("Screen Time/Day", f"{input_data['screen_time_hours']:.1f}h")

    col4, col5, col6 = st.columns(3)
    col4.metric("CGPA", f"{input_data['cgpa']:.2f}")
    col5.metric("Attendance", f"{input_data['attendance_percentage']:.1f}%")
    col6.metric("Physical Activity", f"{input_data['physical_activity_hours']:.1f}h")
