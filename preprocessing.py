
import pandas as pd
from sklearn.model_selection import train_test_split


# Целевая переменная
TARGET_COLUMN = "churn"


# Числовые признаки
NUMERICAL_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled",
]


# Категориальные признаки
CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
]


# Подготовка данных и разбиение на train/test
def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    df = df.copy()

    # Удаляем строки, в которых отсутствует целевая переменная
    df = df.dropna(subset=[TARGET_COLUMN])

    # Проверяем значения целевой переменной
    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Column churn must contain only 0 and 1")

    # Отделяем признаки X от целевой переменной y
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int)

    # Приводим числовые признаки к числовому формату
    for column in NUMERICAL_FEATURES:
        X[column] = pd.to_numeric(X[column], errors="raise")

    # Разделяем данные на train и test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Обрабатываем пропуски в числовых признаках
    # Значения для заполнения рассчитываются только по train
    for column in NUMERICAL_FEATURES:
        median_value = X_train[column].median()

        if pd.isna(median_value):
            median_value = 0

        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    # Обрабатываем пропуски в категориальных признаках
    # Используем наиболее часто встречающееся значение из train
    for column in CATEGORICAL_FEATURES:
        mode_values = X_train[column].mode(dropna=True)

        if mode_values.empty:
            fill_value = "Unknown"
        else:
            fill_value = mode_values.iloc[0]

        X_train[column] = X_train[column].fillna(fill_value)
        X_test[column] = X_test[column].fillna(fill_value)

    return X_train, X_test, y_train, y_test
