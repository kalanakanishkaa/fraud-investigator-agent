"""Train a baseline XGBoost fraud model and save it for the agent's scoring tool."""

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

DATA_PATH = "data/transactions.csv"
MODEL_PATH = "models/fraud_model.joblib"

FEATURES = ["TransactionAmt", "card1", "card2", "addr1", "dist1"]
TARGET = "isFraud"
RANDOM_STATE = 42


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    # Stratify keeps the same fraud ratio in the train and test splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # XGBoost handles missing values natively, so no imputation is needed
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    # Evaluate on data the model has never seen
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    print(f"PR-AUC:  {average_precision_score(y_test, proba):.3f}")
    print(classification_report(y_test, preds, digits=3))

    # Save the model together with its feature list so scoring stays consistent
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()