"""Global state schemas and Pydantic contracts for the Sprints AI Orchestrator.

Maps to Sprints Advanced Agentic AI curriculum modules on LangGraph state
management, typed message protocols, structured assessment schemas, and HITL
placement escalation governance.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class AssessmentFeedback(BaseModel):
    """Structured output schema for Python code grading in Sprints bootcamps."""

    score: float = Field(..., ge=0.0, le=100.0, description="Numeric score from 0 to 100.")
    feedback_points: list[str] = Field(
        default_factory=list,
        description="Actionable technical review points tied to Sprints grading criteria.",
    )
    pass_status: Literal["PASS", "NEEDS_REVISION", "FAIL"] = Field(
        ..., description="Overall grading outcome for the submission."
    )


class JudgeVerdict(BaseModel):
    """Structured rubric evaluation returned by the secondary LLM-as-a-Judge node."""

    approved: bool = Field(..., description="True if grading meets rubric and accuracy standards.")
    critique: str = Field(..., description="Specific rubric gaps to address during refinement.")
    adjusted_score: float | None = Field(
        default=None, ge=0.0, le=100.0, description="Optional rubric-calibrated score."
    )


class PlacementRecommendation(BaseModel):
    """Structured career placement recommendation subject to HITL governance."""

    learner_id: str = Field(..., description="Learner identifier (e.g., SPR-1001).")
    learner_name: str = Field(..., description="Learner full name.")
    partner_name: str = Field(..., description="Target employer partner (e.g., Fawry).")
    is_tier_1_partner: bool = Field(..., description="Whether partner requires Tier-1 HITL sign-off.")
    target_salary_egp: int = Field(..., ge=0, description="Learner target monthly salary in EGP.")
    rationale: str = Field(..., description="Evidence-backed justification from DB & assessment.")
    status: Literal["PENDING_HUMAN_APPROVAL", "APPROVED", "REJECTED", "UNABLE_TO_VERIFY"] = (
        "PENDING_HUMAN_APPROVAL"
    )


class OrchestratorState(TypedDict):
    """Unified StateGraph state shared across Orchestrator, Advisor, and Assessor nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    learner_id: str | None
    intent: Literal["advisor", "assessor", "career_placement", "unknown"] | None
    # Advisor / Agentic RAG fields
    rag_query: str
    retrieved_docs: list[str]
    rag_sufficient: bool
    rag_retries: int
    advisor_response: str | None
    # Assessor / Evaluator-Optimizer fields
    code_submission: str | None
    repl_output: str | None
    assessment_result: dict[str, Any] | None
    judge_verdict: dict[str, Any] | None
    refinement_count: int
    # Career DB & HITL escalation fields
    learner_profile: dict[str, Any] | None
    placement_recommendation: dict[str, Any] | None
    hitl_required: bool
    hitl_decision: dict[str, Any] | None
    # Error / verification fallback flag
    verification_status: Literal["VERIFIED", "UNABLE_TO_VERIFY"]
