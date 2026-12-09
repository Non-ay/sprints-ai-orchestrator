"""Unified LangGraph StateGraph orchestrator with MemorySaver and HITL interrupt.

Maps to the Sprints curriculum module on Multi-Agent Orchestration, TypedDict
State Management, Session Checkpointing via MemorySaver, and Human-in-the-Loop
(HITL) Escalation for Tier-1 Hiring Partners.
"""

from __future__ import annotations

from typing import Any, Literal
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents.advisor_agent import (
    advisor_rag_node,
    advisor_synthesize_node,
    reformulate_query_node,
    route_after_rag,
)
from src.agents.assessor_agent import (
    assessor_execute_node,
    assessor_finalize_node,
    assessor_grade_node,
    judge_node,
    optimizer_refine_node,
    route_after_judge,
)
from src.state import OrchestratorState


def classify_intent_node(state: OrchestratorState) -> dict[str, Any]:
    """Classify learner intent into advisor, assessor, or career_placement."""
    if state.get("code_submission"):
        return {"intent": "assessor"}

    text = ""
    if state.get("messages"):
        last = state["messages"][-1]
        text = str(getattr(last, "content", "")).lower()

    placement_keywords = ("placement", "fawry", "swvl", "e& egypt", "vodafone", "salary", "hire", "career", "employer")
    code_keywords = ("def ", "print(", "grade", "code", "submission", "python snippet", "assert ")

    if any(k in text for k in placement_keywords):
        return {"intent": "career_placement", "rag_query": text}
    if any(k in text for k in code_keywords):
        return {"intent": "assessor"}
    return {"intent": "advisor", "rag_query": text}


def route_from_orchestrator(
    state: OrchestratorState,
) -> Literal["advisor_rag", "assessor_execute"]:
    """Dynamic graph routing between Advisor and Assessor workers."""
    if state.get("intent") == "assessor":
        return "assessor_execute"
    return "advisor_rag"


def hitl_escalation_node(state: OrchestratorState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() for Tier-1 partner placement approval."""
    rec = dict(state.get("placement_recommendation") or {})
    if not state.get("hitl_required", False):
        rec["status"] = "APPROVED"
        return {
            "placement_recommendation": rec,
            "hitl_decision": {"approved": True, "reviewer": "auto-approved"},
        }

    human_review = interrupt(
        {
            "checkpoint": "TIER_1_PLACEMENT_APPROVAL",
            "message": (
                f"Human approval required before recommending {rec.get('learner_name')} "
                f"({rec.get('learner_id')}) to Tier-1 partner {rec.get('partner_name')} "
                f"(Target Salary: {rec.get('target_salary_egp')} EGP)."
            ),
            "recommendation": rec,
        }
    )

    approved = bool(human_review.get("approved", False)) if isinstance(human_review, dict) else bool(human_review)
    rec["status"] = "APPROVED" if approved else "REJECTED"
    decision_msg = AIMessage(
        content=(
            f"[HITL Governance] Placement recommendation for {rec.get('learner_id')} -> "
            f"{rec.get('partner_name')} marked as {rec['status']}."
        )
    )
    return {
        "placement_recommendation": rec,
        "hitl_decision": {"approved": approved, "raw_input": human_review},
        "messages": [decision_msg],
    }


def route_after_advisor_synthesize(
    state: OrchestratorState,
) -> Literal["hitl_escalation", "__end__"]:
    """Escalate to HITL node only when a Tier-1 placement recommendation requires approval."""
    if state.get("hitl_required", False):
        return "hitl_escalation"
    return END


def build_orchestrator_graph(checkpointer: MemorySaver | None = None):
    """Compile the unified Sprints multi-agent StateGraph with MemorySaver checkpointing."""
    memory = checkpointer if checkpointer is not None else MemorySaver()
    builder = StateGraph(OrchestratorState)

    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("advisor_rag", advisor_rag_node)
    builder.add_node("reformulate_query", reformulate_query_node)
    builder.add_node("advisor_synthesize", advisor_synthesize_node)
    builder.add_node("hitl_escalation", hitl_escalation_node)

    builder.add_node("assessor_execute", assessor_execute_node)
    builder.add_node("assessor_grade", assessor_grade_node)
    builder.add_node("judge_node", judge_node)
    builder.add_node("optimizer_refine", optimizer_refine_node)
    builder.add_node("assessor_finalize", assessor_finalize_node)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_from_orchestrator,
        {
            "advisor_rag": "advisor_rag",
            "assessor_execute": "assessor_execute",
        },
    )

    # Advisor Agentic RAG + Self-Reflection loop
    builder.add_conditional_edges(
        "advisor_rag",
        route_after_rag,
        {
            "reformulate": "reformulate_query",
            "synthesize": "advisor_synthesize",
        },
    )
    builder.add_edge("reformulate_query", "advisor_rag")
    builder.add_conditional_edges(
        "advisor_synthesize",
        route_after_advisor_synthesize,
        {
            "hitl_escalation": "hitl_escalation",
            END: END,
        },
    )
    builder.add_edge("hitl_escalation", END)

    # Assessor Evaluator-Optimizer loop (capped at 3 refinement iterations)
    builder.add_edge("assessor_execute", "assessor_grade")
    builder.add_edge("assessor_grade", "judge_node")
    builder.add_conditional_edges(
        "judge_node",
        route_after_judge,
        {
            "refine": "optimizer_refine",
            "finalize": "assessor_finalize",
        },
    )
    builder.add_edge("optimizer_refine", "assessor_grade")
    builder.add_edge("assessor_finalize", END)

    return builder.compile(checkpointer=memory)
