from fastapi import FastAPI
from pydantic import BaseModel

# Создаем приложение FastAPI
app = FastAPI()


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

# Главный эндпоинт
@app.get("/")
def home():
    return {"message": "ml churn service is running"}

# Временный эндпоинт для проверки Pydantic-модели
@app.post("/predict", response_model=FeatureVectorChurn)
def predict(features: FeatureVectorChurn):
    return features

