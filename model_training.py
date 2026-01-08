# ============================================================
# model_training.py
# ============================================================

import os
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from data_pipeline import run_data_pipeline


def run_model_training():
    X, y = run_data_pipeline()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scale_pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print("Test Accuracy:", round(acc, 4))

    os.makedirs("outputs", exist_ok=True)
    joblib.dump(model, "outputs/xgboost_model.pkl")
    print("Model saved successfully.")


if __name__ == "__main__":
    run_model_training()
