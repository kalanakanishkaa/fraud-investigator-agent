"""Quick manual check that all three tools work before wiring them to the agent."""

import pandas as pd

from src.tools import get_fraud_score, get_transaction_details, search_policy


def main() -> None:
    df = pd.read_csv("data/transactions.csv")
    sample_id = int(df[df["isFraud"] == 1].iloc[0]["TransactionID"])
    print(f"Testing with transaction {sample_id}\n")

    print("1) Transaction details:")
    print(get_transaction_details.invoke({"transaction_id": sample_id}), "\n")

    print("2) Fraud score:")
    print(get_fraud_score.invoke({"transaction_id": sample_id}), "\n")

    print("3) Policy search:")
    print(search_policy.invoke({"query": "high amount risk"})[:400])


if __name__ == "__main__":
    main()