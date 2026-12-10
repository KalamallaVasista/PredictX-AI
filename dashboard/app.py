
import sys
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.load_data import load_test_data, COLUMN_NAMES
from src.features.build_features import build_features
from dashboard.explainability import display_shap_explanation


API_URL = "http://127.0.0.1:8000"

MODELS_DIR = PROJECT_ROOT / "models"
CONSTANT_PATH = MODELS_DIR / "constant_columns.joblib"
FEATURE_PATH = MODELS_DIR / "feature_columns.joblib"


st.set_page_config(
    page_title="PredictX AI",
    page_icon="⚙️",
    layout="wide"
)


@st.cache_data
def get_engine_data():
    return load_test_data()


@st.cache_resource
def get_model_config():
    constant_columns = joblib.load(CONSTANT_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    return constant_columns, feature_columns


st.title("⚙️ PredictX AI")
st.subheader("Intelligent Predictive Maintenance Dashboard")

st.markdown(
    """
    Monitor engine sensor behaviour and estimate
    Remaining Useful Life (RUL) using our trained
    Random Forest model.
    """
)

st.divider()

# API connection status
st.header("API Connection Status")

try:
    response = requests.get(f"{API_URL}/", timeout=5)

    if response.status_code == 200:
        st.success("PredictX AI prediction API is connected.")
    else:
        st.error("API returned an unexpected response.")

except requests.exceptions.RequestException:
    st.error("Prediction API is currently unavailable.")

st.divider()

# Load NASA test dataset
st.header("Engine Monitoring")

try:
    test_data = get_engine_data()

    st.success("NASA C-MAPSS FD001 dataset loaded successfully.")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Engines", test_data["engine_id"].nunique())
    col2.metric("Total Sensor Records", len(test_data))
    col3.metric("Available Sensors", 15)

    engine_ids = sorted(test_data["engine_id"].unique())

    selected_engine = st.selectbox(
        "Select Engine",
        engine_ids
    )

    engine_data = test_data[
        test_data["engine_id"] == selected_engine
    ].copy().sort_values("cycle")

    sensor_columns = [
        "sensor_2", "sensor_3", "sensor_4",
        "sensor_6", "sensor_7", "sensor_8",
        "sensor_9", "sensor_11", "sensor_12",
        "sensor_13", "sensor_14", "sensor_15",
        "sensor_17", "sensor_20", "sensor_21"
    ]

    selected_sensor = st.selectbox(
        "Select Sensor",
        sensor_columns
    )

    # Sensor trend chart
    st.subheader(f"{selected_sensor} Trend")

    figure = px.line(
        engine_data,
        x="cycle",
        y=selected_sensor,
        markers=True,
        title=f"Engine {selected_engine} - {selected_sensor}"
    )

    figure.update_layout(
        xaxis_title="Operating Cycle",
        yaxis_title="Sensor Reading"
    )

    st.plotly_chart(figure, use_container_width=True)

    # RUL prediction
    st.divider()
    st.header("Remaining Useful Life Prediction")

    st.write(
        "Estimate the remaining useful life using the "
        "latest five sensor observations for the selected engine."
    )

    if st.button("Predict RUL", type="primary"):

        latest_history = engine_data.tail(5)

        if len(latest_history) < 5:
            st.error("At least five sensor observations are required.")

        else:
            history = []

            for _, row in latest_history.iterrows():
                reading = {
                    "engine_id": int(row["engine_id"]),
                    "cycle": int(row["cycle"]),
                    "setting_1": float(row["setting_1"]),
                    "setting_2": float(row["setting_2"])
                }

                for sensor in sensor_columns:
                    reading[sensor] = float(row[sensor])

                history.append(reading)

            try:
                prediction_response = requests.post(
                    f"{API_URL}/predict",
                    json={"history": history},
                    timeout=30
                )

                if prediction_response.status_code == 200:
                    result = prediction_response.json()

                    predicted_rul = float(
                        result["predicted_rul_cycles"]
                    )

                    st.success("RUL prediction completed successfully.")

                    st.metric(
                        "Predicted Remaining Useful Life",
                        f"{predicted_rul:.2f} cycles"
                    )

                    st.write("Engine ID:", result["engine_id"])
                    st.write("Current Cycle:", result["current_cycle"])
                    st.write("Model:", result["model"])

                    st.caption(result["note"])

                    # Engine health indicator
                    st.divider()
                    st.header("Engine Health Indicator")

                    st.write(
                        "Estimated condition based on the predicted "
                        "Remaining Useful Life."
                    )

                    if predicted_rul > 60:
                        st.success(
                            "Lower Estimated Risk – "
                            "Predicted RUL is above 60 cycles."
                        )

                    elif predicted_rul >= 30:
                        st.warning(
                            "Monitor – "
                            "Predicted RUL is between 30 and 60 cycles."
                        )

                    else:
                        st.error(
                            "Higher Estimated Risk – "
                            "Predicted RUL is below 30 cycles."
                        )

                    st.caption(
                        "These are illustrative project thresholds, "
                        "not validated industrial maintenance limits."
                    )

                    # SHAP explainability
                    st.divider()
                    st.header("Explainable AI - SHAP")

                    st.write(
                        "Understand which sensor features influenced "
                        "the selected engine's RUL prediction."
                    )

                    try:
                        constant_columns, feature_columns = get_model_config()

                        raw_data = pd.DataFrame(history)

                        for column in constant_columns:
                            raw_data[column] = 0.0

                        raw_data = raw_data[COLUMN_NAMES]

                        processed_data = raw_data.drop(
                            columns=constant_columns
                        )

                        engineered_data = build_features(
                            processed_data,
                            window_size=5
                        )

                        model_input = engineered_data.tail(1)[
                            feature_columns
                        ]

                        display_shap_explanation(model_input)

                    except Exception as error:
                        st.warning(
                            f"SHAP explanation could not be generated: {error}"
                        )

                else:
                    st.error(
                        f"Prediction failed: {prediction_response.text}"
                    )

            except requests.exceptions.RequestException as error:
                st.error(f"Could not connect to prediction API: {error}")

except Exception as error:
    st.error(f"Dataset loading failed: {error}")


# Model performance metrics
st.divider()
st.header("📊 Model Performance")

st.write(
    "Evaluation results of the trained Random Forest model "
    "on the official NASA C-MAPSS FD001 test dataset."
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("MAE", "13.70 cycles")
metric2.metric("RMSE", "18.49 cycles")
metric3.metric("R² Score", "0.8021")
metric4.metric("NASA Score", "611.77")

st.caption(
    "MAE and RMSE are measured in cycles. "
    "Higher R² indicates better explanatory performance. "
    "A lower NASA score indicates better performance."
)


st.divider()

st.caption(
    "Dataset: NASA C-MAPSS FD001 | "
    "Model: Random Forest | "
    "Predictions are research estimates, not certified maintenance advice."
)
