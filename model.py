from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


def create_preprocessor():

    # Обработка числовых признаков
    numerical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    # Обработка категориальных признаков
    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    # Объединяем два преобразователя
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numerical_transformer,
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return preprocessor


def create_classifier(
    model_type: str,
    hyperparameters: dict,
):

    if model_type == "logreg":

        default_params = {
            "max_iter": 1000,
            "random_state": 42,
        }

        params = {
            **default_params,
            **hyperparameters,
        }

        return LogisticRegression(**params)

    elif model_type == "random_forest":

        default_params = {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "random_state": 42,
            "n_jobs": -1,
        }

        params = {
            **default_params,
            **hyperparameters,
        }

        return RandomForestClassifier(**params)

    else:
        raise ValueError(
            f"Unsupported model type: {model_type}"
        )


def train_churn_model(
    X_train,
    y_train,
    model_type: str = "logreg",
    hyperparameters: dict | None = None,
):

    if hyperparameters is None:
        hyperparameters = {}

    # Создаём предобработку
    preprocessor = create_preprocessor()

    # Создаём выбранный классификатор
    classifier = create_classifier(
        model_type=model_type,
        hyperparameters=hyperparameters,
    )

    # Объединяем предобработку и модель
    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "classifier",
                classifier,
            ),
        ]
    )

    # Обучаем всю цепочку
    model.fit(X_train, y_train)

    return model