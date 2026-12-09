# Sprints Multi-Agent AI Career & Assessment Orchestrator

Stateful multi-agent architecture built with **LangGraph**, **LangChain**, **ChromaDB**, **Pydantic**, **Python REPL**, and **SQLite** to support Sprints bootcamps across MENA.

## Submission Structure
- `data/sprints_learner_db.csv`: Learner records (`learner_id`, `name`, `bootcamp_track`, `completed_modules`, `python_assignment_score`, `target_salary_egp`, `preferred_employers`, `readiness_status`).
- `data/curriculum_docs/`: Sprints curriculum markdown documents chunked at 500 tokens with 50-token overlap.
- `src/state.py`: Global `OrchestratorState` (`TypedDict`) and Pydantic schemas (`AssessmentFeedback`, `JudgeVerdict`, `PlacementRecommendation`).
- `src/agents/orchestrator.py`: Unified `StateGraph` with dynamic intent routing, `MemorySaver` per-thread isolation, and `interrupt()` HITL escalation for Tier-1 partners (e.g., Fawry).
- `src/agents/advisor_agent.py`: Agentic RAG workflow with self-reflection query reformulation and DB-grounded placement rationale.
- `src/agents/assessor_agent.py`: Sandboxed REPL execution + Pydantic grading + LLM-as-a-Judge Evaluator-Optimizer loop (capped at 3 iterations).
- `src/tools/`: `rag_retriever.py`, `code_repl.py`, and `db_queries.py` (with `'Unable to verify'` error fallbacks).
- `notebooks/evaluator_optimizer_loop.ipynb`: Evaluation notebook for latency and refinement iterations.
- `docs/`: Placeholder/reference deliverables for `technical_report.pdf` and `final_presentation.pdf`.

## Quick Start
```bash
pip install -r requirements.txt
python -m src.main
```
