from pydantic import BaseModel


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
