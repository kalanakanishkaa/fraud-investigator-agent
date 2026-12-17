"""Tools exposed to the fraud investigation agent."""

from pathlib import Path

import joblib
import pandas as pd
from langchain_core.tools import tool

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("models/fraud_model.joblib")
POLICY_DIR = Path("data/policies")

TRANSACTION_COLUMNS = [
    "TransactionID",
    "TransactionAmt",
    "card1",
    "card2",
    "addr1",
    "dist1",
]

_transactions = pd.read_csv(DATA_PATH)
_bundle = joblib.load(MODEL_PATH)
_model = _bundle["model"]
_features = _bundle["features"]


def _clean(record: dict) -> dict:
    """Convert numpy types and NaN values into plain JSON-friendly values."""
    cleaned = {}
    for key, value in record.items():
        if pd.isna(value):
            cleaned[key] = None
        elif hasattr(value, "item"):
            cleaned[key] = value.item()
        else:
            cleaned[key] = value
    return cleaned


def _find_transaction(transaction_id: int) -> pd.DataFrame:
    return _transactions[_transactions["TransactionID"] == transaction_id]


@tool
def get_transaction_details(transaction_id: int) -> dict:
    """Get a transaction's details and the history of other transactions on the same card."""
    row = _find_transaction(transaction_id)
    if row.empty:
        return {"error": f"Transaction {transaction_id} not found"}

    card_id = row.iloc[0]["card1"]
    history = _transactions[
        (_transactions["card1"] == card_id)
        & (_transactions["TransactionID"] != transaction_id)
    ]
    avg_amount = history["TransactionAmt"].mean() if len(history) else None

    # Converting the row to records keeps each column's original type (IDs stay integers)
    transaction = row[TRANSACTION_COLUMNS].to_dict("records")[0]

    return {
        "transaction": _clean(transaction),
        "card_history_count": int(len(history)),
        "card_avg_amount": None if avg_amount is None else round(float(avg_amount), 2),
    }


@tool
def get_fraud_score(transaction_id: int) -> dict:
    """Return the ML model's fraud probability (0 to 1) for a transaction."""
    row = _find_transaction(transaction_id)
    if row.empty:
        return {"error": f"Transaction {transaction_id} not found"}

    probability = float(_model.predict_proba(row[_features])[0, 1])
    return {"fraud_probability": round(probability, 4)}


@tool
def search_policy(query: str) -> str:
    """Search the fraud policy documents and return the most relevant rules."""
    words = {w for w in query.lower().split() if len(w) > 3}
    scored = []
    for path in POLICY_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        score = sum(1 for w in words if w in text.lower())
        if score > 0:
            scored.append((score, path.name, text))

    if not scored:
        return "No relevant policy found."

    scored.sort(reverse=True)
    return "\n\n".join(f"[{name}]\n{text}" for _, name, text in scored[:3])