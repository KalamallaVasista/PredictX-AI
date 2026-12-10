
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "predictx_random_forest.joblib"
FEATURE_PATH = PROJECT_ROOT / "models" / "feature_columns.joblib"


@st.cache_resource
def load_explainer():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained Random Forest model not found.")

    if not FEATURE_PATH.exists():
        raise FileNotFoundError("Feature configuration not found.")

    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    explainer = shap.TreeExplainer(model)

    return explainer, feature_columns


def display_shap_explanation(model_input):

    explainer, feature_columns = load_explainer()

    if list(model_input.columns) != list(feature_columns):
        raise ValueError(
            "Input features do not match the trained model configuration."
        )

    raw_shap_values = explainer.shap_values(model_input)

    if isinstance(raw_shap_values, list):
        raw_shap_values = raw_shap_values[0]

    shap_values = np.asarray(raw_shap_values)
    shap_values = np.squeeze(shap_values)

    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    if shap_values.shape == (len(feature_columns), 1):
        shap_values = shap_values.T

    if shap_values.shape != (1, len(feature_columns)):
        raise ValueError(
            f"Unexpected SHAP output shape: {shap_values.shape}"
        )

    # Feature importance for this prediction
    importance = pd.DataFrame({
        "Feature": feature_columns,
        "SHAP Importance": np.abs(shap_values[0])
    })

    importance = importance.sort_values(
        by="SHAP Importance",
        ascending=False
    ).head(10)

    st.subheader("Top 10 Features Influencing Prediction")

    figure, axis = plt.subplots(figsize=(10, 5))

    axis.barh(
        importance["Feature"][::-1],
        importance["SHAP Importance"][::-1]
    )

    axis.set_xlabel("Absolute SHAP Value")
    axis.set_ylabel("Feature")
    axis.set_title("Feature Importance for Selected Prediction")

    figure.tight_layout()

    st.pyplot(figure)
    plt.close(figure)

    # Prediction explanation
    st.subheader("Prediction Explanation")

    st.write(
        "SHAP values explain how each feature contributes "
        "to the model's predicted RUL relative to its baseline."
    )

    baseline = np.asarray(explainer.expected_value).reshape(-1)[0]

    contribution_data = pd.DataFrame({
        "Feature": feature_columns,
        "SHAP Value": shap_values[0]
    })

    contribution_data["Absolute SHAP Value"] = (
        contribution_data["SHAP Value"].abs()
    )

    contribution_data = contribution_data.sort_values(
        by="Absolute SHAP Value",
        ascending=False
    ).head(10)

    st.write(
        "Model baseline prediction:",
        round(float(baseline), 2),
        "cycles"
    )

    st.dataframe(
        contribution_data[["Feature", "SHAP Value"]],
        use_container_width=True,
        hide_index=True
    )
