from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from src.mp185.train import create_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET, CONFIGURATIONS

df = pd.read_csv("data/processed/train_clean.csv")

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

best_model = None
best_mae = float("inf")
best_config = None

for config in CONFIGURATIONS:
    model = create_pipeline(config["n_estimators"], config["max_depth"])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    if mae < best_mae:
        best_mae = mae
        best_model = model
        best_config = config

print("Best V1 configuration:", best_config)
print("Overall V1 MAE:", round(best_mae, 4))

test_results = X_test.copy()
test_results["actual"] = y_test
test_results["prediction"] = best_model.predict(X_test)
test_results["team"] = test_results["team"]

print("\nV1 MAE PER TEAM")
for team, group in test_results.groupby("team"):
    mae = mean_absolute_error(group["actual"], group["prediction"])
    print(f"{team}: MAE = {mae:.4f}")