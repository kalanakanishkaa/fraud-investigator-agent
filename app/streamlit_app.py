"""Streamlit demo UI for the fraud investigation agent.

Run from the project root: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import streamlit as st

from src.agent import investigate, resume_investigation
from src.schemas import InvestigationResult, ReviewStatus, RiskLevel

st.set_page_config(page_title="Fraud Investigator Agent", page_icon="🕵️", layout="centered")

RISK_ICONS = {RiskLevel.LOW: "🟢", RiskLevel.MEDIUM: "🟠", RiskLevel.HIGH: "🔴"}


@st.cache_data
def load_transactions() -> pd.DataFrame:
    return pd.read_csv("data/transactions.csv")


def pick_example(label: int) -> None:
    df = load_transactions()
    st.session_state["tx_id"] = int(df[df["isFraud"] == label].sample(1)["TransactionID"].iloc[0])
    st.session_state.pop("result", None)


def render_report(result: InvestigationResult) -> None:
    report = result.report
    icon = RISK_ICONS[report.risk_level]
    left, right = st.columns(2)
    left.metric("Risk level", f"{icon} {report.risk_level.value}")
    probability = report.fraud_probability
    right.metric("Model fraud probability", "n/a" if probability is None else f"{probability:.1%}")

    st.subheader("Evidence")
    for item in report.evidence:
        st.markdown(f"- {item}")

    st.subheader("Policy rules applied")
    for item in report.policy_rules_applied:
        st.markdown(f"- {item}")

    if report.data_gaps:
        st.subheader("Data gaps")
        for item in report.data_gaps:
            st.markdown(f"- {item}")

    st.subheader("Recommended action")
    st.info(report.recommended_action)


def render_review(result: InvestigationResult) -> None:
    if result.review_status == ReviewStatus.PENDING:
        st.warning("HIGH risk: the agent is paused and needs an analyst decision.")
        note = st.text_input("Analyst note (optional)", key="analyst_note")
        approve_col, reject_col = st.columns(2)
        decision = None
        if approve_col.button("Approve action", type="primary", use_container_width=True):
            decision = True
        if reject_col.button("Reject action", use_container_width=True):
            decision = False
        if decision is not None:
            with st.spinner("Recording the analyst decision..."):
                st.session_state["result"] = resume_investigation(
                    result.thread_id, approved=decision, note=note
                )
            st.rerun()
    elif result.review_status in (ReviewStatus.APPROVED, ReviewStatus.REJECTED):
        message = f"Analyst decision: {result.review_status.value}"
        if result.analyst_note:
            message += f" - {result.analyst_note}"
        st.success(message)


def main() -> None:
    df = load_transactions()
    st.title("🕵️ Fraud Investigator Agent")
    st.caption(
        "LangGraph agent that investigates a transaction with SQL-style lookup, "
        "ML fraud scoring and policy search. HIGH risk cases need analyst approval."
    )

    st.session_state.setdefault("tx_id", int(df.iloc[0]["TransactionID"]))

    st.markdown("**Pick a demo transaction or enter an ID**")
    fraud_col, normal_col = st.columns(2)
    fraud_col.button("Random fraud example", on_click=pick_example, args=(1,), use_container_width=True)
    normal_col.button("Random normal example", on_click=pick_example, args=(0,), use_container_width=True)

    transaction_id = st.number_input("Transaction ID", step=1, key="tx_id")

    if st.button("Investigate", type="primary"):
        try:
            with st.spinner("Agent is investigating..."):
                st.session_state["result"] = investigate(int(transaction_id))
        except Exception as error:  # noqa: BLE001 - show a friendly message in the UI
            st.session_state.pop("result", None)
            st.error(f"Investigation failed: {error}")

    result = st.session_state.get("result")
    if result is not None:
        st.divider()
        render_report(result)
        render_review(result)

        # Ground truth is shown only because this is a demo on labelled data
        row = df[df["TransactionID"] == result.report.transaction_id]
        if not row.empty:
            with st.expander("Demo only: ground truth label"):
                st.write("Actual fraud" if int(row.iloc[0]["isFraud"]) == 1 else "Actual normal transaction")


main()