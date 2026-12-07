# PredictX AI - Intelligent Predictive Maintenance & Machine Failure Forecasting System

## Overview

PredictX AI is a machine learning project designed to estimate the Remaining Useful Life (RUL) of industrial engines using sensor data.

The system analyzes historical engine operating conditions and sensor measurements to identify degradation patterns and predict how many operational cycles an engine may have remaining before failure.

The goal is to demonstrate how predictive analytics and machine learning can support proactive maintenance planning and reduce unexpected equipment downtime.

## Business Problem

Traditional maintenance approaches often rely on fixed schedules or respond only after equipment failure.

These approaches can lead to:
- Unexpected equipment breakdowns.
- Increased maintenance costs.
- Unplanned operational downtime.
- Inefficient replacement of machine components.

PredictX AI explores a data-driven approach to estimating equipment degradation and supporting predictive maintenance decisions.

## Project Objectives

- Understand and analyze industrial sensor data.
- Perform data cleaning and preprocessing.
- Generate Remaining Useful Life (RUL) labels.
- Engineer meaningful features from sensor measurements.
- Build and compare machine learning regression models.
- Evaluate model performance using appropriate metrics.
- Explain model predictions using SHAP.
- Develop a prediction API using FastAPI.
- Build an interactive dashboard using Streamlit.

## Dataset

**Planned dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset.

**Initial subset:** FD001.

The dataset contains simulated turbofan engine sensor measurements collected across operating cycles under degradation conditions.

The project will initially focus on FD001 before considering additional subsets.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | PyTorch (optional experiment) |
| Explainable AI | SHAP |
| API Development | FastAPI |
| Dashboard | Streamlit |
| Experiment Tracking | MLflow |
| Testing | Pytest |
| Deployment | Docker |
| Version Control | Git, GitHub |

## Project Workflow

1. Data collection and understanding.
2. Exploratory Data Analysis (EDA).
3. Data preprocessing.
4. RUL label generation.
5. Feature engineering.
6. Machine learning model development.
7. Model evaluation and comparison.
8. Model explainability using SHAP.
9. Prediction API development.
10. Interactive dashboard development.
11. Testing, documentation, and deployment preparation.

## Model Evaluation

The models will be evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)
- NASA asymmetric scoring function

Model performance will be reported only after experiments have been completed.

## Planned System Architecture

```text
NASA C-MAPSS Dataset
         |
         v
 Data Preprocessing
         |
         v
 Feature Engineering
         |
         v
 RUL Label Generation
         |
         v
 Machine Learning Models
         |
         v
 Model Evaluation
         |
         v
 SHAP Explainability
         |
         v
 FastAPI Prediction Service
         |
         v
 Streamlit Dashboard
```

## Important Note

This project uses simulated engine degradation data for research and educational purposes. Predictions are experimental estimates and are not certified maintenance recommendations.

## Project Status

**Status:** Initial development - Day 1.

This repository will be updated as the project progresses.

## Author

**PredictX AI Project**