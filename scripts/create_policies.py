"""Generate sample fraud policy documents used by the agent's policy search tool."""

from pathlib import Path

POLICY_DIR = Path("data/policies")

POLICIES = {
    "high_amount.md": """# High Amount Transactions

Transactions with an amount significantly above the card's historical average
must be treated as elevated risk.

- Amount more than 5 times the card's average: flag as MEDIUM risk.
- Amount more than 10 times the card's average: flag as HIGH risk.
- Always compare against the card's own history, not a global average.
""",
    "new_card_activity.md": """# New or Low-History Cards

Cards with very little transaction history cannot be reliably profiled.

- Fewer than 3 previous transactions: treat history as insufficient.
- Insufficient history combined with a high amount requires manual review.
- Do not mark a transaction as safe based on history alone when history is thin.
""",
    "location_distance.md": """# Address and Distance Mismatch

A large distance between the billing address and the transaction location
is a common fraud indicator.

- Distance above 500 units: raise risk by one level.
- Missing address or distance data: note the data gap in the report.
- Distance alone is never sufficient to block a card.
""",
    "model_score_thresholds.md": """# Fraud Model Score Thresholds

The fraud model returns a probability between 0 and 1.

- Score below 0.20: LOW risk, no action unless other rules trigger.
- Score from 0.20 to 0.50: MEDIUM risk, recommend monitoring.
- Score above 0.50: HIGH risk, recommend analyst review.
- The model score is one signal and must be combined with other evidence.
""",
    "escalation_procedure.md": """# Escalation and Actions

Recommended actions by final risk level.

- LOW: approve, no further action.
- MEDIUM: approve with monitoring and notify the customer by message.
- HIGH: hold the transaction and require human analyst approval before release.
- Every HIGH risk decision must include at least two pieces of supporting evidence.
""",
}


def main() -> None:
    POLICY_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in POLICIES.items():
        (POLICY_DIR / name).write_text(content, encoding="utf-8")
    print(f"Created {len(POLICIES)} policy files in {POLICY_DIR}")


if __name__ == "__main__":
    main()