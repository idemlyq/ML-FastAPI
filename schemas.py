from typing import Any, Literal
from pydantic import BaseModel, Field

# Модель входных признаков клиента
class FeatureVectorChurn(BaseModel):
    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int


# Модель строки обучающего датасета
class DatasetRowChurn(FeatureVectorChurn):
    churn: int

class PredictionResponseChurn(BaseModel):
    churn: int = Field(
        description="Предсказанный класс: 0 — клиент останется, 1 — клиент уйдёт",
        examples=[1],
    )
    probability_stay: float = Field(
        description="Вероятность того, что клиент останется",
        examples=[0.25],
    )
    probability_churn: float = Field(
        description="Вероятность оттока клиента",
        examples=[0.75],
    )

class TrainingConfigChurn(BaseModel):
    model_type: Literal["logreg", "random_forest"] = Field(
        default="logreg",
        description="Type of machine learning model",
    )

    hyperparameters: dict[str, Any] = Field(
        default_factory=dict,
        description="Hyperparameters for the selected model",
    )