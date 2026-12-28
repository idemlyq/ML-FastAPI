
from dataset import load_dataset
from preprocessing import prepare_data


# Загружаем исходный датасет
df = load_dataset()

# Подготавливаем данные
X_train, X_test, y_train, y_test = prepare_data(df)

# Выводим размеры выборок
print("Train size:", len(X_train))
print("Test size:", len(X_test))

# Проверяем размеры матриц признаков
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# Проверяем распределение классов
print("\nTrain churn distribution:")
print(y_train.value_counts(normalize=True))

print("\nTest churn distribution:")
print(y_test.value_counts(normalize=True))

# Проверяем пропуски
print("\nMissing values in X_train:")
print(X_train.isna().sum())

print("\nMissing values in X_test:")
print(X_test.isna().sum())
