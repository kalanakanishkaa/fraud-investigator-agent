"""Evaluate the fraud investigation agent on a labelled held-out test set.

Usage: python -m eval.run_eval
"""

import time
from pathlib import Path

import joblib
import pandas as pd
from langchain_core.messages import AIMessage, ToolMessage
from sklearn.model_selection import train_test_split

from src.agent import get_agent, investigate
from src.schemas import RiskLevel

DATA_PATH = "data/transactions.csv"
MODEL_PATH = "models/fraud_model.joblib"
OUTPUT_DIR = Path("eval")

N_PER_CLASS = 15
RANDOM_STATE = 42
PAUSE_SECONDS = 5
MAX_ATTEMPTS = 3
BASELINE_THRESHOLD = 0.20

EXPECTED_TOOLS = {"get_transaction_details", "get_fraud_score", "search_policy"}


def build_test_set(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Sample cases from the same held-out split the model never trained on."""
    _, X_test, _, _ = train_test_split(
        df[features], df["isFraud"], test_size=0.2, stratify=df["isFraud"], random_state=RANDOM_STATE
    )
    held_out = df.loc[X_test.index]
    fraud = held_out[held_out["isFraud"] == 1].sample(N_PER_CLASS, random_state=RANDOM_STATE)
    normal = held_out[held_out["isFraud"] == 0].sample(N_PER_CLASS, random_state=RANDOM_STATE)
    return pd.concat([fraud, normal]).sample(frac=1, random_state=RANDOM_STATE)


def tool_stats(thread_id: str) -> dict:
    """Count tool calls, failures and which tools were used in one investigation."""
    config = {"configurable": {"thread_id": thread_id}}
    messages = get_agent().get_state(config).values["messages"]

    called, results, failures = set(), 0, 0
    for message in messages:
        if isinstance(message, AIMessage):
            called.update(call["name"] for call in message.tool_calls)
        elif isinstance(message, ToolMessage):
            results += 1
            content = str(message.content)
            if message.status == "error" or content.startswith('{"error"'):
                failures += 1
    return {
        "tool_calls": results,
        "tool_failures": failures,
        "all_tools_called": EXPECTED_TOOLS.issubset(called),
    }


def run_case(transaction_id: int) -> dict | None:
    """Run one investigation with retries (free-tier APIs can rate limit)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            start = time.perf_counter()
            result = investigate(transaction_id)
            latency = time.perf_counter() - start
            return {
                "risk_level": result.report.risk_level.value,
                "agent_probability": result.report.fraud_probability,
                "latency_s": round(latency, 1),
                **tool_stats(result.thread_id),
            }
        except Exception as error:  # noqa: BLE001 - keep the evaluation running
            print(f"  attempt {attempt} failed: {type(error).__name__}")
            time.sleep(15 * attempt)
    return None


def confusion_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return {
        "accuracy": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    bundle = joblib.load(MODEL_PATH)
    model, features = bundle["model"], bundle["features"]

    cases = build_test_set(df, features)
    rows = []
    for i, (_, case) in enumerate(cases.iterrows(), start=1):
        transaction_id = int(case["TransactionID"])
        print(f"[{i}/{len(cases)}] transaction {transaction_id}")
        outcome = run_case(transaction_id)
        rows.append(
            {
                "transaction_id": transaction_id,
                "true_label": int(case["isFraud"]),
                "model_probability": float(model.predict_proba(case[features].to_frame().T.astype(float))[0, 1]),
                **(outcome or {"risk_level": None}),
            }
        )
        time.sleep(PAUSE_SECONDS)

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_DIR / "results.csv", index=False)

    done = results[results["risk_level"].notna()].copy()
    errors = len(results) - len(done)

    # The agent flags a case when it rates it MEDIUM or HIGH
    agent_pred = done["risk_level"].isin([RiskLevel.MEDIUM.value, RiskLevel.HIGH.value]).astype(int)
    model_pred = (done["model_probability"] >= BASELINE_THRESHOLD).astype(int)
    agent_m = confusion_metrics(done["true_label"], agent_pred)
    model_m = confusion_metrics(done["true_label"], model_pred)

    total_calls = int(done["tool_calls"].sum())
    tool_success = 1 - done["tool_failures"].sum() / total_calls if total_calls else 0.0

    lines = [
        f"Evaluated {len(done)} of {len(results)} cases "
        f"({N_PER_CLASS} fraud + {N_PER_CLASS} normal, held-out split). Failed runs: {errors}.",
        "",
        "| Metric | Model only (score >= 0.20) | Agent (MEDIUM or HIGH) |",
        "|---|---|---|",
        f"| Accuracy | {model_m['accuracy']:.1%} | {agent_m['accuracy']:.1%} |",
        f"| Precision | {model_m['precision']:.1%} | {agent_m['precision']:.1%} |",
        f"| Recall | {model_m['recall']:.1%} | {agent_m['recall']:.1%} |",
        "",
        "| Agent behaviour | Value |",
        "|---|---|",
        f"| Tool-call success rate | {tool_success:.1%} |",
        f"| Cases where all 3 tools were used | {done['all_tools_called'].mean():.1%} |",
        f"| Average latency per investigation | {done['latency_s'].mean():.1f} s |",
        f"| HIGH risk cases sent to analyst | {int((done['risk_level'] == 'HIGH').sum())} |",
    ]
    report = "\n".join(lines)
    (OUTPUT_DIR / "results.md").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()