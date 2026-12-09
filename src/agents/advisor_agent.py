"""Advisor Agent with Agentic RAG and self-reflection conditional loop.

Maps to the Sprints curriculum module on Agentic RAG, Query Reformulation,
Self-Reflection Loops, and Database-Grounded Career & Placement Guidance.
"""

from __future__ import annotations

from typing import Any, Literal
from langchain_core.messages import AIMessage, ToolMessage

from src.state import OrchestratorState
from src.tools.db_queries import fetch_learner_record
from src.tools.rag_retriever import retrieve_curriculum_context

TIER_1_PARTNERS = {"fawry", "e& egypt", "swvl", "vodafone egypt"}


def _is_context_sufficient(query: str, docs: list[str]) -> bool:
    """Heuristic/rubric check determining whether retrieved chunks cover the query."""
    if not docs:
        return False
    combined = " ".join(docs).lower()
    keywords = [w.strip("?.,!").lower() for w in query.split() if len(w) > 3]
    if not keywords:
        return True
    overlap = sum(1 for kw in set(keywords) if kw in combined)
    return overlap >= 1


def reformulate_query_node(state: OrchestratorState) -> dict[str, Any]:
    """Reformulate the RAG query when initial curriculum retrieval is insufficient."""
    current_query = state.get("rag_query") or ""
    retries = state.get("rag_retries", 0) + 1
    expanded = f"{current_query} Sprints curriculum LangGraph checkpointing REPL evaluation placement"
    return {
        "rag_query": expanded.strip(),
        "rag_retries": retries,
    }


def advisor_rag_node(state: OrchestratorState) -> dict[str, Any]:
    """Retrieve curriculum context from ChromaDB and evaluate context sufficiency."""
    query = state.get("rag_query") or ""
    if not query and state.get("messages"):
        last_msg = state["messages"][-1]
        query = getattr(last_msg, "content", "")

    retrieval = retrieve_curriculum_context(query=query)
    docs = retrieval.get("documents", [])
    sufficient = _is_context_sufficient(query, docs)

    tool_msg = ToolMessage(
        content=f"ChromaDB retrieved {len(docs)} chunk(s) in {retrieval.get('latency_ms', 0)} ms (sufficient={sufficient}).",
        tool_call_id="advisor_rag_lookup",
    )
    return {
        "rag_query": query,
        "retrieved_docs": docs,
        "rag_sufficient": sufficient,
        "messages": [tool_msg],
    }


def route_after_rag(state: OrchestratorState) -> Literal["reformulate", "synthesize"]:
    """Conditional edge enforcing self-reflection before answering or escalating."""
    if state.get("rag_sufficient", False):
        return "synthesize"
    if state.get("rag_retries", 0) >= 2:
        return "synthesize"
    return "reformulate"


def advisor_synthesize_node(state: OrchestratorState) -> dict[str, Any]:
    """Synthesize curriculum guidance or prepare a Tier-1 placement recommendation for HITL."""
    learner_id = state.get("learner_id")
    intent = state.get("intent")
    docs = state.get("retrieved_docs", [])
    summary_context = docs[0][:350] if docs else "Sprints curriculum reference context."

    profile: dict[str, Any] | None = None
    if learner_id:
        try:
            db_res = fetch_learner_record(learner_id=learner_id)
            if db_res.get("found"):
                profile = db_res["record"]
        except Exception:
            msg = AIMessage(content="Unable to verify learner record from SQLite database.")
            return {
                "advisor_response": msg.content,
                "verification_status": "UNABLE_TO_VERIFY",
                "hitl_required": False,
                "messages": [msg],
            }

    if intent == "career_placement" and profile:
        preferred_raw = str(profile.get("preferred_employers", ""))
        partners = [p.strip() for p in preferred_raw.split(",") if p.strip()]
        tier1_matched = [p for p in partners if p.lower() in TIER_1_PARTNERS]
        target_partner = tier1_matched[0] if tier1_matched else (partners[0] if partners else "Fawry")
        is_tier1 = target_partner.lower() in TIER_1_PARTNERS

        rec = {
            "learner_id": profile["learner_id"],
            "learner_name": profile["name"],
            "partner_name": target_partner,
            "is_tier_1_partner": is_tier1,
            "target_salary_egp": int(profile["target_salary_egp"]),
            "readiness_status": profile["readiness_status"],
            "completed_modules": int(profile["completed_modules"]),
            "python_assignment_score": int(profile["python_assignment_score"]),
            "rationale": (
                f"{profile['name']} ({profile['bootcamp_track']}) has {profile['completed_modules']} "
                f"completed modules, Python score {profile['python_assignment_score']}, target salary "
                f"{profile['target_salary_egp']} EGP, and status '{profile['readiness_status']}'."
            ),
            "status": "PENDING_HUMAN_APPROVAL" if is_tier1 else "APPROVED",
        }
        draft_text = (
            f"Draft career placement recommendation for {profile['name']} ({profile['learner_id']}) "
            f"-> Partner: {target_partner} | Target Salary: {profile['target_salary_egp']} EGP. "
            f"{'Tier-1 HITL approval required before final placement.' if is_tier1 else 'Standard placement ready.'}"
        )
        return {
            "learner_profile": profile,
            "placement_recommendation": rec,
            "hitl_required": is_tier1,
            "advisor_response": draft_text,
            "verification_status": "VERIFIED",
            "messages": [AIMessage(content=draft_text)],
        }

    answer = (
        f"[Sprints Advisor] Based on Sprints curriculum context: {summary_context}"
        + (f" | Learner context loaded for {profile['name']} ({profile['learner_id']})." if profile else "")
    )
    return {
        "learner_profile": profile,
        "advisor_response": answer,
        "hitl_required": False,
        "verification_status": "VERIFIED",
        "messages": [AIMessage(content=answer)],
    }
