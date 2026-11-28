import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import mean_absolute_error
from mp185.train import create_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

TRAIN_CLEAN_PATH = ROOT / "data" / "processed" / "train_clean.csv"
LATER_CLEAN_PATH = ROOT / "data" / "processed" / "later_clean.csv"
V1_MODEL_PATH = ROOT / "models" / "model.joblib"
MLFLOW_DB_PATH = ROOT / "mlflow.db"

EXPERIMENT_NAME = "MP185-Helpline-Call-Length"
MODEL_NAME = "MP185-Helpline-Call-Length"


def run_stage4_retraining():
    print("=" * 60)
    print("STAGE 4: V2 RETRAINING AND MODEL COMPARISON")
    print("=" * 60)

    # 1. Load data
    train_clean = pd.read_csv(TRAIN_CLEAN_PATH)
    later_clean = pd.read_csv(LATER_CLEAN_PATH)
    v1_model = joblib.load(V1_MODEL_PATH)

    print(f"Loaded train_clean: {train_clean.shape} rows")
    print(f"Loaded later_clean: {later_clean.shape} rows")

    # 2. Sort later.csv chronologically
    later_sorted = later_clean.sort_values("date").reset_index(drop=True)

    # 3. Chronological 70% / 30% split of later.csv
    split_idx = int(len(later_sorted) * 0.7)
    later_train_70 = later_sorted.iloc[:split_idx].reset_index(drop=True)
    eval_30 = later_sorted.iloc[split_idx:].reset_index(drop=True)

    # Combine train.csv + first 70% of later.csv
    train_combined = pd.concat([train_clean, later_train_70], ignore_index=True)

    train_rows = len(train_combined)
    eval_rows = len(eval_30)

    train_start, train_end = train_combined["date"].min(), train_combined["date"].max()
    eval_start, eval_end = eval_30["date"].min(), eval_30["date"].max()

    print(f"\n--- Data Split Information ---")
    print(f"Training rows : {train_rows} (1000 from train.csv + {len(later_train_70)} from later.csv)")
    print(f"Training dates: {train_start} to {train_end}")
    print(f"Evaluation rows: {eval_rows} (last 30% of later.csv)")
    print(f"Evaluation dates: {eval_start} to {eval_end}")

    assert train_rows == 1210, f"Expected 1210 training rows, got {train_rows}"
    assert eval_rows == 90, f"Expected 90 evaluation rows, got {eval_rows}"

    # 4. Train V2 pipeline (fit only on training data)
    X_train = train_combined[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_train = train_combined[TARGET]

    X_eval = eval_30[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_eval = eval_30[TARGET]

    print("\nTraining V2 model pipeline...")
    v2_model = create_pipeline(n_estimators=200, max_depth=10)
    v2_model.fit(X_train, y_train)

    # 5. Evaluate both V1 and V2 on exactly the same 90 evaluation rows
    v1_preds = v1_model.predict(X_eval)
    v2_preds = v2_model.predict(X_eval)

    v1_mae = float(mean_absolute_error(y_eval, v1_preds))
    v2_mae = float(mean_absolute_error(y_eval, v2_preds))

    threshold = v1_mae * 0.85
    improvement_pct = ((v1_mae - v2_mae) / v1_mae) * 100
    qualifies = v2_mae <= threshold
    decision = "promote" if qualifies else "keep"

    print("\n--- Model Performance Comparison ---")
    print(f"V1 Overall MAE         : {v1_mae:.4f}")
    print(f"V2 Overall MAE         : {v2_mae:.4f}")
    print(f"Promotion Threshold    : {threshold:.4f} (V1 * 0.85)")
    print(f"MAE Improvement        : {improvement_pct:.2f}%")
    print(f"Qualifies for Promotion: {qualifies}")
    print(f"Decision               : {decision}")

    # Team-wise MAE
    team_metrics = {}
    print("\n--- Team-wise Performance ---")
    for team in sorted(eval_30["team"].unique()):
        mask = eval_30["team"] == team
        m1 = float(mean_absolute_error(y_eval[mask], v1_preds[mask]))
        m2 = float(mean_absolute_error(y_eval[mask], v2_preds[mask]))
        team_metrics[team] = {"v1_mae": m1, "v2_mae": m2}
        print(f"  {team:<12}: V1 MAE = {m1:.4f} | V2 MAE = {m2:.4f} | Imp = {((m1 - m2)/m1)*100:.2f}%")

    # 6. MLflow Tracking
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    with mlflow.start_run(run_name="RandomForest-v2-retrain") as run:
        run_id = run.info.run_id
        print(f"\nMLflow Run started: {run_id}")

        # Log params
        mlflow.log_params({
            "model_type": "RandomForestRegressor",
            "n_estimators": 200,
            "max_depth": 10,
            "random_state": 42,
            "train_rows": train_rows,
            "eval_rows": eval_rows,
            "train_date_start": train_start,
            "train_date_end": train_end,
            "eval_date_start": eval_start,
            "eval_date_end": eval_end,
            "promotion_rule": "V2 MAE <= V1 MAE * 0.85",
            "promotion_decision": decision
        })

        # Log metrics
        mlflow.log_metric("v1_mae_on_check", v1_mae)
        mlflow.log_metric("v2_mae_on_check", v2_mae)
        mlflow.log_metric("mae_threshold", threshold)
        mlflow.log_metric("mae_improvement_pct", improvement_pct)

        for team, vals in team_metrics.items():
            clean_team = team.replace(" ", "_").lower()
            mlflow.log_metric(f"v1_mae_{clean_team}", vals["v1_mae"])
            mlflow.log_metric(f"v2_mae_{clean_team}", vals["v2_mae"])

        # Log model artifact
        mlflow.sklearn.log_model(
            sk_model=v2_model,
            name="model",
            serialization_format="cloudpickle"
        )
        print("Model artifact logged to MLflow")

        # 7. Model Registration & Promotion
        if qualifies:
            model_uri = f"runs:/{run_id}/model"
            reg_model = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
            new_version = int(reg_model.version)
            client.set_registered_model_alias(MODEL_NAME, "champion", new_version)
            print(f"V2 Registered as Version {new_version} of model '{MODEL_NAME}'")
            print(f"Alias '@champion' updated to Version {new_version}")

            # Also update models/model.joblib so service uses the new champion
            joblib.dump(v2_model, V1_MODEL_PATH)
            print(f"Updated {V1_MODEL_PATH} with promoted V2 champion model")
        else:
            print("Promotion rule not met; existing champion retained.")

    return {
        "v1_mae": v1_mae,
        "v2_mae": v2_mae,
        "threshold": threshold,
        "improvement_pct": improvement_pct,
        "decision": decision,
        "run_id": run_id,
        "version": new_version if qualifies else 2,
        "team_metrics": team_metrics,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "train_start": train_start,
        "train_end": train_end,
        "eval_start": eval_start,
        "eval_end": eval_end
    }


if __name__ == "__main__":
    run_stage4_retraining()
