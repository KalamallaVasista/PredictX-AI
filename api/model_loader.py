
from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "predictx_random_forest.joblib"
FEATURE_PATH = MODELS_DIR / "feature_columns.joblib"


def load_model_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature configuration not found: {FEATURE_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    if len(feature_columns) != model.n_features_in_:
        raise ValueError(
            "Model feature count does not match feature configuration."
        )

    return model, feature_columns
