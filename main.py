import logging

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import pandas as pd

from fastapi import FastAPI, Query, HTTPException, Body, Request
from sklearn.metrics import accuracy_score, f1_score
from schemas import (
    FeatureVectorChurn,
    PredictionResponseChurn,
    TrainingConfigChurn,
    ErrorResponse,
)
from dataset import load_dataset, load_dataset_rows
from preprocessing import (
    prepare_data,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)
from model import train_churn_model
from model_storage import save_churn_model, load_churn_model
from model_state import model_state

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Загружаем сохранённую модель при запуске приложения
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        saved_data = load_churn_model()

        if saved_data is not None:
            model_state["model"] = saved_data["model"]
            model_state["trained_at"] = saved_data["trained_at"]
            model_state["metrics"] = saved_data["metrics"]
            model_state["model_type"] = saved_data.get("model_type")
            model_state["hyperparameters"] = saved_data.get(
                "hyperparameters"
            )

            print("Churn model loaded successfully")

        else:
            print("Saved churn model not found")

    except Exception as error:
        model_state.update({
            "model": None,
            "trained_at": None,
            "metrics": None,
            "model_type": None,
            "hyperparameters": None,
        })

        print(f"Failed to load churn model: {error}")

    yield


# Создаём приложение FastAPI
app = FastAPI(lifespan=lifespan)

@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException,
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": f"HTTP_{exc.status_code}",
            "message": (
                exc.detail
                if isinstance(exc.detail, str)
                else "HTTP request error"
            ),
            "details": (
                exc.detail
                if not isinstance(exc.detail, str)
                else None
            ),
        },
        headers=exc.headers,
    )


# Главный эндпоинт
@app.get("/")
def home():
    return {"message": "ml churn service is running"}


@app.post(
    "/predict",
    response_model=PredictionResponseChurn | list[PredictionResponseChurn],
    summary="Predict customer churn",
    description=(
        "Predicts whether one customer or multiple customers "
        "will leave the service."
    ),
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Invalid customer data",
        },
        500: {
            "model": ErrorResponse,
            "description": "Prediction failed",
        },
        503: {
            "model": ErrorResponse,
            "description": "Model is not trained",
        },
    },
)
def predict_churn(
    payload: FeatureVectorChurn | list[FeatureVectorChurn] = Body(...)
):
    model = model_state["model"]

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Churn model is not trained. "
                "Please train the model using POST /model/train."
            ),
        )

    # Приводим один объект или список объектов к единому формату
    customers = payload if isinstance(payload, list) else [payload]

    if not customers:
        raise HTTPException(
            status_code=400,
            detail="Customer list must not be empty",
        )

    # Преобразуем Pydantic-модели в DataFrame
    input_data = pd.DataFrame(
        [customer.model_dump() for customer in customers],
        columns=FEATURE_COLUMNS,
    )

    # Получаем предсказанные классы
    try:
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

    except Exception:
        logger.exception("Churn prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate churn prediction",
        )

    # Находим позиции классов 0 и 1
    try:
        predictions = model.predict(input_data)
        probabilities = model.predict_proba(input_data)

        classes = list(model.classes_)

        stay_index = classes.index(0)
        churn_index = classes.index(1)

        results = []

        for prediction, probability in zip(
                predictions,
                probabilities,
        ):
            results.append(
                PredictionResponseChurn(
                    churn=int(prediction),
                    probability_stay=round(
                        float(probability[stay_index]),
                        4,
                    ),
                    probability_churn=round(
                        float(probability[churn_index]),
                        4,
                    ),
                )
            )

    except Exception:
        logger.exception("Churn prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate churn prediction",
        )

    results = []

    for prediction, probability in zip(predictions, probabilities):
        results.append(
            PredictionResponseChurn(
                churn=int(prediction),
                probability_stay=round(
                    float(probability[stay_index]), 4
                ),
                probability_churn=round(
                    float(probability[churn_index]), 4
                ),
            )
        )

    # Если передали одного клиента, возвращаем один объект
    if isinstance(payload, FeatureVectorChurn):
        return results[0]

    # Если передали список, возвращаем список
    return results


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
@app.post(
    "/model/train",
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Dataset or model training error",
        },
        404: {
            "model": ErrorResponse,
            "description": "Dataset not found",
        },
        422: {
            "model": ErrorResponse,
            "description": "Invalid training configuration",
        },
        500: {
            "model": ErrorResponse,
            "description": "Failed to save model or internal server error",
        },
    },
)
def train_model_endpoint(config: TrainingConfigChurn):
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

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="Dataset is empty",
        )

    try:
        X_train, X_test, y_train, y_test = prepare_data(df)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot prepare dataset: {error}",
        )

    if y_train.nunique() < 2:
        raise HTTPException(
            status_code=400,
            detail="Training dataset must contain both churn classes",
        )

    try:
        model = train_churn_model(
            X_train=X_train,
            y_train=y_train,
            model_type=config.model_type,
            hyperparameters=config.hyperparameters,
        )

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Model training failed: {error}",
        )

    y_pred = model.predict(X_test)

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

    trained_at = datetime.now(timezone.utc).isoformat()

    try:
        save_churn_model(
            model=model,
            trained_at=trained_at,
            metrics=metrics,
            model_type=config.model_type,
            hyperparameters=config.hyperparameters,
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to save model: {error}",
        )

    model_state["model"] = model
    model_state["trained_at"] = trained_at
    model_state["metrics"] = metrics
    model_state["model_type"] = config.model_type
    model_state["hyperparameters"] = config.hyperparameters

    return {
        "message": "Model trained and saved successfully",
        "model_type": config.model_type,
        "hyperparameters": config.hyperparameters,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "trained_at": trained_at,
        "metrics": metrics,
    }


# Проверка состояния обученной модели
@app.get("/model/status")
def model_status_endpoint():
    is_trained = model_state["model"] is not None

    return {
        "is_trained": is_trained,
        "trained_at": model_state["trained_at"],
        "metrics": model_state["metrics"],
        "model_type": model_state["model_type"],
        "hyperparameters": model_state["hyperparameters"],
    }

@app.get("/model/schema")
def model_schema_endpoint():

    return {
        "model_name": "Churn Prediction Model",
        "target": {
            "name": "churn",
            "description": (
                "Customer churn: "
                "0 - customer stays, "
                "1 - customer leaves"
            ),
        },
        "features": [
            {
                "name": "monthly_fee",
                "type": "float",
                "description": "Monthly customer fee",
                "example": 1200.0,
            },
            {
                "name": "usage_hours",
                "type": "float",
                "description": "Monthly usage hours",
                "example": 50.0,
            },
            {
                "name": "support_requests",
                "type": "integer",
                "description": "Number of support requests",
                "example": 2,
            },
            {
                "name": "account_age_months",
                "type": "integer",
                "description": "Account age in months",
                "example": 12,
            },
            {
                "name": "failed_payments",
                "type": "integer",
                "description": "Number of failed payments",
                "example": 1,
            },
            {
                "name": "autopay_enabled",
                "type": "integer",
                "description": "Autopay enabled: 0 or 1",
                "example": 1,
            },
            {
                "name": "region",
                "type": "string",
                "description": "Customer region",
                "example": "Moscow",
            },
            {
                "name": "device_type",
                "type": "string",
                "description": "Customer device type",
                "example": "Mobile",
            },
            {
                "name": "payment_method",
                "type": "string",
                "description": "Customer payment method",
                "example": "Card",
            },
        ],
    }


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    details = []

    for error in exc.errors():
        field = ".".join(
            str(part)
            for part in error["loc"]
            if part != "body"
        )

        details.append({
            "field": field,
            "message": error["msg"],
        })

    return JSONResponse(
        status_code=422,
        content={
            "code": "VALIDATION_ERROR",
            "message": "Request validation failed",
            "details": details,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(
    request: Request,
    exc: Exception,
):
    logger.exception(
        "Unhandled error while processing %s %s",
        request.method,
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected server error occurred",
            "details": None,
        },
    )