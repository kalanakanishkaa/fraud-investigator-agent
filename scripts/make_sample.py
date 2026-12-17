"""Create a small, balanced sample of the IEEE-CIS transactions for the project."""

import os

import pandas as pd

SOURCE_PATH = os.path.expanduser(r"~\Downloads\train_transaction.csv")
OUTPUT_PATH = "data/transactions.csv"

COLUMNS = [
    "TransactionID",
    "TransactionAmt",
    "card1",
    "card2",
    "addr1",
    "dist1",
    "isFraud",
]

N_FRAUD = 500
N_NORMAL = 4500
RANDOM_STATE = 42


def main() -> None:
    # Read only the columns the project needs to keep memory usage low
    df = pd.read_csv(SOURCE_PATH, usecols=COLUMNS)

    # Keep all fraud examples we need and add a larger set of normal ones
    fraud = df[df["isFraud"] == 1].sample(N_FRAUD, random_state=RANDOM_STATE)
    normal = df[df["isFraud"] == 0].sample(N_NORMAL, random_state=RANDOM_STATE)

    # Combine and shuffle so fraud rows are not grouped together
    sample = pd.concat([fraud, normal]).sample(frac=1, random_state=RANDOM_STATE)

    sample.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(sample)} rows to {OUTPUT_PATH}")
    print(f"Fraud rows: {int(sample['isFraud'].sum())}")


if __name__ == "__main__":
    main()