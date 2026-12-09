"""Smoke tests for Sprints Multi-Agent AI Career & Assessment Orchestrator."""

from pathlib import Path
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.agents.orchestrator import build_orchestrator_graph
from src.tools.code_repl import execute_sandboxed_python
from src.tools.db_queries import init_sqlite_from_csv
from src.tools.rag_retriever import chunk_curriculum_text


def test_chunking_500_50():
    sample = " ".join([f"tok{i}" for i in range(1100)])
    chunks = chunk_curriculum_text(sample, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 3
    assert len(chunks[0].split()) == 500


def test_repl_blocks_unsafe_import():
    res = execute_sandboxed_python("import os
print(os.getcwd())")
    assert res["ok"] is False
    assert "Unable to verify" not in str(res["error"])


def test_graph_hitl_interrupt_and_resume():
    base = Path(__file__).resolve().parent.parent
    init_sqlite_from_csv(
        csv_path=base / "data" / "sprints_learner_db.csv",
        db_path=base / "data" / "sprints_learner_db.sqlite",
    )
    graph = build_orchestrator_graph(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "test_hitl_spr_1001"}}
    paused = graph.invoke(
        {
            "messages": [HumanMessage(content="Check Fawry placement eligibility")],
            "learner_id": "SPR-1001",
            "rag_retries": 0,
            "refinement_count": 0,
            "verification_status": "VERIFIED",
        },
        config=cfg,
    )
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume={"approved": True}), config=cfg)
    assert resumed["placement_recommendation"]["status"] == "APPROVED"
