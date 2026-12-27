from pathlib import Path

import pandas as pd

from schemas import DatasetRowChurn


# Определяем путь к CSV-файлу
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "churn_dataset.csv"


# Обязательные столбцы датасета
REQUIRED_COLUMNS = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "region",
    "device_type",
    "payment_method",
    "autopay_enabled",
    "churn",
]


# Читаем CSV-файл
def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    return df


# Преобразуем строки CSV в Pydantic-объекты
def load_dataset_rows() -> list[DatasetRowChurn]:
    df = load_dataset()

    rows = []

    for row in df.to_dict(orient="records"):
        dataset_row = DatasetRowChurn(**row)
        rows.append(dataset_row)

    return rows
