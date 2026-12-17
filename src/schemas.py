"""Data models for the fraud investigation report and its review workflow."""

from enum import Enum

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class ReviewStatus(str, Enum):
    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class InvestigationReport(BaseModel):
    """Structured result of a fraud investigation."""

    transaction_id: int = Field(description="ID of the investigated transaction")
    risk_level: RiskLevel = Field(description="Final risk level")
    fraud_probability: float | None = Field(
        default=None, description="ML model fraud probability between 0 and 1, if available"
    )
    evidence: list[str] = Field(description="Facts from the tools that support the decision")
    policy_rules_applied: list[str] = Field(description="Policy rules that influenced the decision")
    data_gaps: list[str] = Field(
        default_factory=list, description="Missing or unreliable data noticed during the investigation"
    )
    recommended_action: str = Field(description="Recommended next action for the bank")


class InvestigationResult(BaseModel):
    """Report plus the state of the human review step."""

    thread_id: str
    report: InvestigationReport
    review_status: ReviewStatus
    analyst_note: str | None = None