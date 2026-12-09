"""CLI entry point and end-to-end walkthrough for the Sprints AI Orchestrator.

Demonstrates curriculum Q&A via Agentic RAG, sandboxed Python grading with
Evaluator-Optimizer refinement, and Tier-1 HITL placement escalation with
MemorySaver session isolation.
"""

from __future__ import annotations

from pathlib import Path
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agents.orchestrator import build_orchestrator_graph
from src.tools.db_queries import init_sqlite_from_csv
from src.tools.rag_retriever import ingest_curriculum_to_chroma


def run_demo() -> None:
    """Execute a complete multi-turn demonstration across Advisor, Assessor, and HITL."""
    base_dir = Path(__file__).resolve().parent.parent
    init_sqlite_from_csv(
        csv_path=base_dir / "data" / "sprints_learner_db.csv",
        db_path=base_dir / "data" / "sprints_learner_db.sqlite",
    )
    ingest_curriculum_to_chroma(
        docs_dir=base_dir / "data" / "curriculum_docs",
        persist_dir=base_dir / "data" / "chroma_sprints",
    )

    graph = build_orchestrator_graph(checkpointer=MemorySaver())

    # 1. Curriculum Q&A
    cfg_advisor = {"configurable": {"thread_id": "thread_SPR_1001_advisor"}}
    out_advisor = graph.invoke(
        {
            "messages": [HumanMessage(content="How does MemorySaver isolate learner context in LangGraph?")],
            "learner_id": "SPR-1001",
            "rag_retries": 0,
            "refinement_count": 0,
            "verification_status": "VERIFIED",
        },
        config=cfg_advisor,
    )
    print("1) Advisor Output:", out_advisor.get("advisor_response"))

    # 2. Code Grading
    cfg_assessor = {"configurable": {"thread_id": "thread_SPR_1001_assessor"}}
    out_assessor = graph.invoke(
        {
            "messages": [HumanMessage(content="Please grade my Python function.")],
            "learner_id": "SPR-1001",
            "code_submission": "def normalize(x):
    return round(x / 100.0, 2)

print(normalize(85))",
            "refinement_count": 0,
            "verification_status": "VERIFIED",
        },
        config=cfg_assessor,
    )
    print("2) Assessor Result:", out_assessor.get("assessment_result"))

    # 3. Tier-1 Placement Escalation (HITL interrupt + resume)
    cfg_career = {"configurable": {"thread_id": "thread_SPR_1001_career"}}
    paused = graph.invoke(
        {
            "messages": [HumanMessage(content="Evaluate career placement readiness for Fawry and target salary.")],
            "learner_id": "SPR-1001",
            "rag_retries": 0,
            "refinement_count": 0,
            "verification_status": "VERIFIED",
        },
        config=cfg_career,
    )
    print("3a) Paused for HITL:", paused.get("__interrupt__"))
    resumed = graph.invoke(Command(resume={"approved": True, "reviewer": "Youssef El-Sherif"}), config=cfg_career)
    print("3b) Resumed Placement Status:", resumed.get("placement_recommendation", {}).get("status"))


if __name__ == "__main__":
    run_demo()
