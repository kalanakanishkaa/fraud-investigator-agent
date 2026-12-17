"""Command line entry point.

Usage:
    python -m scripts.investigate                 # first known fraud transaction
    python -m scripts.investigate 3567775         # a specific transaction
    python -m scripts.investigate --riskiest      # transaction with the highest model score
"""

import sys

import joblib
import pandas as pd

from src.agent import investigate, resume_investigation
from src.schemas import InvestigationResult, ReviewStatus


def pick_riskiest_transaction() -> int:
    df = pd.read_csv("data/transactions.csv")
    bundle = joblib.load("models/fraud_model.joblib")
    scores = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    return int(df.loc[scores.argmax(), "TransactionID"])


def pick_transaction() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--riskiest":
        return pick_riskiest_transaction()
    if len(sys.argv) > 1:
        return int(sys.argv[1])
    df = pd.read_csv("data/transactions.csv")
    return int(df[df["isFraud"] == 1].iloc[0]["TransactionID"])


def print_result(result: InvestigationResult) -> None:
    print(result.report.model_dump_json(indent=2))
    print(f"\nReview status: {result.review_status.value}")
    if result.analyst_note:
        print(f"Analyst note: {result.analyst_note}")


def main() -> None:
    transaction_id = pick_transaction()
    print(f"Investigating transaction {transaction_id}...\n")

    result = investigate(transaction_id)
    print_result(result)

    if result.review_status == ReviewStatus.PENDING:
        print("\nHIGH risk: analyst approval required.")
        answer = input("Approve the recommended action? (y/n): ").strip().lower()
        note = input("Optional note: ").strip()
        result = resume_investigation(result.thread_id, approved=answer == "y", note=note)
        print("\n--- After analyst review ---")
        print_result(result)


if __name__ == "__main__":
    main()