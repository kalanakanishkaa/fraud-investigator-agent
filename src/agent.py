"""LangGraph fraud investigation agent with a human approval step for HIGH risk cases."""

import os
import uuid

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from src.schemas import (
    InvestigationReport,
    InvestigationResult,
    ReviewStatus,
    RiskLevel,
)
from src.tools import get_fraud_score, get_transaction_details, search_policy

load_dotenv()

SYSTEM_PROMPT = """You are a fraud investigation analyst at a bank.
You are given a transaction ID. Investigate it using the available tools:
1. get_transaction_details: fetch the transaction and the card's history.
2. get_fraud_score: fetch the ML model's fraud probability.
3. search_policy: look up the bank's fraud policy rules relevant to the evidence.

Rules:
- Use only facts returned by the tools. Never invent data.
- Always call all three tools before concluding.
- If data is missing, say so explicitly.
"""

REPORT_PROMPT = """Using only the investigation above, produce the final structured report.
Do not add facts that were not returned by the tools."""

TOOLS = [get_transaction_details, get_fraud_score, search_policy]


class InvestigationState(MessagesState):
    """Graph state: the conversation plus the report and the review outcome."""

    report: dict
    review_status: str
    analyst_note: str


def _build_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))


def build_agent(checkpointer=None):
    """Build and compile the investigation graph."""
    llm_with_tools = _build_llm().bind_tools(TOOLS)
    reporter = _build_llm().with_structured_output(InvestigationReport)

    def agent_node(state: InvestigationState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    def report_node(state: InvestigationState) -> dict:
        # Turn the full investigation into a validated structured report
        messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + state["messages"]
            + [HumanMessage(content=REPORT_PROMPT)]
        )
        report = reporter.invoke(messages)
        return {"report": report.model_dump(mode="json")}

    def route_after_report(state: InvestigationState) -> str:
        # Only HIGH risk cases need a human decision
        if state["report"]["risk_level"] == RiskLevel.HIGH.value:
            return "approval"
        return END

    def approval_node(state: InvestigationState) -> dict:
        # Execution pauses here until a human resumes the graph with a decision
        decision = interrupt(
            {
                "transaction_id": state["report"]["transaction_id"],
                "report": state["report"],
                "question": "Approve the recommended action?",
            }
        )
        approved = bool(decision.get("approved"))
        status = ReviewStatus.APPROVED if approved else ReviewStatus.REJECTED
        return {
            "review_status": status.value,
            "analyst_note": decision.get("note") or "",
        }

    graph = StateGraph(InvestigationState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("report", report_node)
    graph.add_node("approval", approval_node)

    graph.add_edge(START, "agent")
    # If the model asked for a tool, run it; otherwise move on to the report
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "report"})
    graph.add_edge("tools", "agent")
    graph.add_conditional_edges("report", route_after_report, {"approval": "approval", END: END})
    graph.add_edge("approval", END)

    return graph.compile(checkpointer=checkpointer)


# One shared agent with an in-memory checkpointer so paused runs can be resumed
_AGENT = None


def get_agent():
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent(checkpointer=MemorySaver())
    return _AGENT


def _to_result(thread_id: str) -> InvestigationResult:
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = get_agent().get_state(config)
    values = snapshot.values

    if snapshot.next:
        status = ReviewStatus.PENDING
    else:
        status = ReviewStatus(values.get("review_status", ReviewStatus.NOT_REQUIRED.value))

    return InvestigationResult(
        thread_id=thread_id,
        report=InvestigationReport.model_validate(values["report"]),
        review_status=status,
        analyst_note=values.get("analyst_note") or None,
    )


def investigate(transaction_id: int) -> InvestigationResult:
    """Investigate a transaction. HIGH risk cases stop with review_status PENDING."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 15}
    get_agent().invoke(
        {"messages": [HumanMessage(content=f"Investigate transaction {transaction_id}.")]},
        config=config,
    )
    return _to_result(thread_id)


def resume_investigation(thread_id: str, approved: bool, note: str = "") -> InvestigationResult:
    """Resume a paused investigation with the analyst's decision."""
    config = {"configurable": {"thread_id": thread_id}}
    get_agent().invoke(Command(resume={"approved": approved, "note": note}), config=config)
    return _to_result(thread_id)