from dataset import load_dataset
from preprocessing import (
    prepare_data,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
)


df = load_dataset()

X_train, X_test, y_train, y_test = prepare_data(df)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

print("\nNumerical features:")
print(NUMERICAL_FEATURES)

print("\nCategorical features:")
print(CATEGORICAL_FEATURES)

print("\nAll features:")
print(FEATURE_COLUMNS)

print("\nMissing values in X_train:")
print(X_train.isnull().sum())

print("\nMissing values in X_test:")
print(X_test.isnull().sum())

print("\nTarget distribution in train:")
print(y_train.value_counts(normalize=True))

print("\nTarget distribution in test:")
print(y_test.value_counts(normalize=True))
