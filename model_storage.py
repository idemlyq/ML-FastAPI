from pathlib import Path
import joblib


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"


def save_churn_model(
    model,
    trained_at,
    metrics,
    model_type,
    hyperparameters,
):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "trained_at": trained_at,
        "metrics": metrics,
        "model_type": model_type,
        "hyperparameters": hyperparameters,
    }

    joblib.dump(model_data, MODEL_PATH)


def load_churn_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)

