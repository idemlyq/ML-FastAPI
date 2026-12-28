
from dataset import load_dataset
from preprocessing import prepare_data
from model import train_churn_model

from sklearn.metrics import accuracy_score, f1_score


# Загружаем датасет
df = load_dataset()

# Разделяем данные на train и test
X_train, X_test, y_train, y_test = prepare_data(df)

# Обучаем модель
model = train_churn_model(X_train, y_train)

# Делаем предсказания на тестовой выборке
y_pred = model.predict(X_test)

# Рассчитываем метрики
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Model training completed!")
print("Accuracy:", round(accuracy, 4))
print("F1-score:", round(f1, 4))
