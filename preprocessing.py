import pandas as pd

from sklearn.model_selection import train_test_split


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


# Все признаки модели в едином порядке
FEATURE_COLUMNS = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES
)


def prepare_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
):
    df = df.copy()

    # Проверяем наличие всех необходимых колонок
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    # Удаляем строки без целевой переменной
    df = df.dropna(subset=[TARGET_COLUMN])

    # Проверяем значения целевой переменной
    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Column churn must contain only 0 and 1"
        )

    # Выделяем признаки
    X = df[FEATURE_COLUMNS].copy()

    # Преобразуем числовые признаки в числа
    for column in NUMERICAL_FEATURES:
        X[column] = pd.to_numeric(
            X[column],
            errors="raise",
        )

    # Выделяем целевую переменную
    y = df[TARGET_COLUMN].astype(int)

    # Разделяем данные на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test