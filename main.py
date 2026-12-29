from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Query, HTTPException
from sklearn.metrics import accuracy_score, f1_score

from schemas import FeatureVectorChurn
from dataset import load_dataset, load_dataset_rows
from preprocessing import prepare_data
from model import train_churn_model
from model_storage import save_churn_model, load_churn_model
from model_state import model_state


# Загружаем сохранённую модель при запуске приложения
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        saved_data = load_churn_model()

        if saved_data is not None:
            model_state["model"] = saved_data["model"]
            model_state["trained_at"] = saved_data["trained_at"]
            model_state["metrics"] = saved_data["metrics"]

            print("Churn model loaded successfully")

        else:
            print("Saved churn model not found")

    except Exception as error:
        # Если файл повреждён или несовместим,
        # приложение всё равно сможет запуститься
        model_state["model"] = None
        model_state["trained_at"] = None
        model_state["metrics"] = None

        print(f"Failed to load churn model: {error}")

    yield


# Создаём приложение FastAPI
app = FastAPI(lifespan=lifespan)



# Главный эндпоинт
@app.get("/")
def home():
    return {"message": "ml churn service is running"}


# Временный эндпоинт второго дня
@app.post("/predict", response_model=FeatureVectorChurn)
def predict(features: FeatureVectorChurn):
    return features


# Просмотр первых N строк датасета
@app.get("/dataset/preview")
def dataset_preview(
    limit: int = Query(default=5, ge=1, le=100)
):
    rows = load_dataset_rows()

    preview = [
        row.model_dump()
        for row in rows[:limit]
    ]

    return {
        "rows_returned": len(preview),
        "data": preview
    }


# Информация о датасете
@app.get("/dataset/info")
def dataset_info():
    df = load_dataset()

    churn_counts = df["churn"].value_counts(dropna=False)

    churn_distribution = {
        str(int(label)) if pd.notna(label) else "missing": int(count)
        for label, count in churn_counts.items()
    }

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "churn_distribution": churn_distribution
    }


# Информация о разбиении датасета на train и test
@app.get("/dataset/split-info")
def dataset_split_info():
    # Загружаем исходный датасет
    df = load_dataset()

    # Разделяем данные
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Функция для подсчета классов
    def get_class_distribution(y):
        counts = y.value_counts().reindex([0, 1], fill_value=0)

        return {
            "0": int(counts[0]),
            "1": int(counts[1]),
        }

    return {
        "train": {
            "rows": len(X_train),
            "columns": len(X_train.columns),
            "churn_distribution": get_class_distribution(y_train),
        },
        "test": {
            "rows": len(X_test),
            "columns": len(X_test.columns),
            "churn_distribution": get_class_distribution(y_test),
        },
    }




# Обучение и сохранение модели churn
@app.post("/model/train")
def train_model_endpoint():

    # Загружаем датасет
    try:
        df = load_dataset()

    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    # Проверяем, что датасет не пустой
    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Dataset is empty",
        )

    # Подготавливаем train и test
    try:
        X_train, X_test, y_train, y_test = prepare_data(df)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot prepare dataset: {error}",
        )

    # Проверяем наличие двух классов в train
    if y_train.nunique() < 2:
        raise HTTPException(
            status_code=400,
            detail="Training dataset must contain both churn classes",
        )

    # Обучаем модель
    try:
        model = train_churn_model(X_train, y_train)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Model training failed: {error}",
        )

    # Делаем предсказания на тестовой выборке
    y_pred = model.predict(X_test)

    # Рассчитываем метрики
    accuracy = accuracy_score(y_test, y_pred)

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0,
    )

    metrics = {
        "accuracy": round(float(accuracy), 4),
        "f1": round(float(f1), 4),
    }

    # Фиксируем время обучения
    trained_at = datetime.now(timezone.utc).isoformat()

    # Сохраняем модель и метрики на диск
    try:
        save_churn_model(
            model=model,
            trained_at=trained_at,
            metrics=metrics,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save model: {error}",
        )

    # Обновляем состояние приложения
    model_state["model"] = model
    model_state["trained_at"] = trained_at
    model_state["metrics"] = metrics

    return {
        "message": "Model trained and saved successfully",
        "model": "LogisticRegression",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "trained_at": trained_at,
        "metrics": metrics,
    }


# Проверка состояния обученной модели
@app.get("/model/status")
def model_status_endpoint():

    # Проверяем, загружена ли модель
    is_trained = model_state["model"] is not None

    return {
        "is_trained": is_trained,
        "trained_at": model_state["trained_at"],
        "metrics": model_state["metrics"],
    }
