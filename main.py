
from fastapi import FastAPI, Query
import pandas as pd
from schemas import FeatureVectorChurn
from dataset import load_dataset, load_dataset_rows
from preprocessing import prepare_data

# Создаем приложение FastAPI
app = FastAPI()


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


