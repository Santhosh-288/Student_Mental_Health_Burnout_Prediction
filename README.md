# Student Mental Health Burnout Prediction

A complete machine learning mini-project for predicting student burnout levels (Low / Medium / High) using lifestyle, academic, and mental health indicators.

## Project Overview

This project implements an end-to-end ML pipeline:

1. **Data Preprocessing** – load, clean, encode, and scale features
2. **Model Training** – Random Forest Classifier with balanced class weights
3. **Evaluation** – accuracy, precision, recall, F1-score, confusion matrix
4. **Deployment** – Streamlit web app for interactive predictions

## Dataset

Place your dataset at:

```
data/raw/student_mental_health_burnout.csv
```

**Expected columns (20):**

| Column | Type | Description |
|--------|------|-------------|
| student_id | ID | Unique student identifier (dropped during training) |
| age | Numerical | Student age |
| gender | Categorical | Male, Female, Other |
| course | Categorical | Field of study |
| year | Categorical | 1st, 2nd, 3rd, 4th |
| daily_study_hours | Numerical | Hours spent studying per day |
| daily_sleep_hours | Numerical | Hours of sleep per day |
| screen_time_hours | Numerical | Daily screen time |
| stress_level | Categorical | Low, Medium, High |
| anxiety_score | Numerical | 1–10 |
| depression_score | Numerical | 1–10 |
| academic_pressure_score | Numerical | 1–10 |
| financial_stress_score | Numerical | 1–10 |
| social_support_score | Numerical | 1–10 |
| physical_activity_hours | Numerical | Weekly physical activity |
| sleep_quality | Categorical | Poor, Average, Good |
| attendance_percentage | Numerical | 0–100 |
| cgpa | Numerical | Cumulative GPA |
| internet_quality | Categorical | Poor, Average, Good |
| burnout_level | Target | Low, Medium, High |

**Note:** Some CSV exports store all fields inside one quoted column (header embedded in the column name). The pipeline detects and splits this automatically.

**Courses in dataset:** BTech, BCA, BSc, BBA, MBA, MCA

## Project Structure

```
Student_Mental_Health_Burnout_Prediction/
├── app/
│   ├── components/
│   │   └── charts.py          # Plotly visualization components
│   └── streamlit_app.py       # Interactive web dashboard
├── data/
│   ├── raw/                   # Original CSV dataset
│   └── processed/             # Encoded & cleaned data
├── models/
│   ├── trained/               # Saved model, scaler, encoders
│   └── evaluation/            # metrics.json
├── reports/
│   ├── figures/               # Confusion matrix plot
│   └── literature/            # Project references
├── src/
│   ├── data_preprocessing.py  # Loading, encoding, scaling
│   ├── train_model.py         # Random Forest training
│   ├── evaluate_model.py      # Metrics & confusion matrix
│   ├── predict.py             # Inference wrapper
│   └── utils.py               # Constants, paths, logging
├── run.py                     # Pipeline entry point
├── requirements.txt
└── README.md
```

## Setup

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your dataset

Copy `student_mental_health_burnout.csv` into `data/raw/`.

## Usage

### Run the full pipeline

```bash
python run.py
```

This executes preprocessing → training → evaluation in sequence.

### Run individual steps

```bash
python run.py --preprocess    # Data preprocessing only
python run.py --train         # Train the model
python run.py --evaluate      # Evaluate and save metrics
python run.py --app           # Launch Streamlit dashboard
```

### Launch the web app

```bash
python run.py --app
# or
streamlit run app/streamlit_app.py
```

## Model Details

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Algorithm | Random Forest | Handles mixed feature types, robust to outliers |
| Scaling | StandardScaler | Normalizes numerical features |
| Encoding | LabelEncoder | Maps categorical strings to integers |
| Split | 80/20 stratified | Preserves class distribution |
| Class weight | balanced | Mitigates class imbalance |

### Saved Artifacts

After training, the following files are created in `models/trained/`:

- `burnout_model.joblib` – trained Random Forest
- `scaler.joblib` – StandardScaler fitted on training data
- `label_encoders.joblib` – encoders for all categorical columns + target
- `feature_columns.joblib` – ordered list of feature column names

## Evaluation Outputs

- `models/evaluation/metrics.json` – accuracy, precision, recall, F1
- `reports/figures/confusion_matrix.png` – confusion matrix heatmap

## Streamlit App Features

- Input sliders and dropdowns for all 18 feature fields
- Burnout level prediction with confidence percentage
- Probability bar chart for all three classes
- Lifestyle summary metrics
- Radar chart of wellness indicators
- Contextual recommendations based on prediction

## For University Viva / Report

Key talking points:

1. **Problem Statement** – Early detection of student burnout using ML
2. **Data Pipeline** – Modular preprocessing with missing value imputation
3. **Feature Engineering** – Label encoding + standard scaling
4. **Model Selection** – Random Forest for interpretability and performance
5. **Evaluation Metrics** – Multi-class classification metrics with confusion matrix
6. **Deployment** – Streamlit app demonstrating real-time inference

## Disclaimer

This tool is developed for **educational and research purposes only**. It is not a substitute for professional mental health diagnosis or counseling. Always consult qualified healthcare providers for mental health concerns.

## License

This project is intended for academic use.
