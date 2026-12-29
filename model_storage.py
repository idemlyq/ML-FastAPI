
from pathlib import Path

import joblib


# Путь к сохранённой модели
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "churn_model.joblib"


# Сохраняем модель и информацию о её обучении
def save_churn_model(model, trained_at, metrics):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_data = {
        "model": model,
        "trained_at": trained_at,
        "metrics": metrics,
    }

    joblib.dump(model_data, MODEL_PATH)


# Загружаем модель и информацию о её обучении
def load_churn_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)
