# One-Page Project Charter — Sprints Multi-Agent AI Career & Assessment Orchestrator

- **Problem Statement:** Rapid growth in Sprints' MENA bootcamps (including Advanced Agentic AI) strains manual academic advising, Python grading, and career matching with employers such as Fawry, e& Egypt, Swvl, and Vodafone Egypt.
- **Scope:** Unified LangGraph `StateGraph` orchestrator, Agentic RAG over ChromaDB (500-token chunks, 50-token overlap, <1000ms target), sandboxed Python REPL grader with Pydantic schemas and a 3-iteration Evaluator-Optimizer loop, SQLite learner verification, `MemorySaver` session isolation, and `interrupt()` HITL approval for Tier-1 placements.
- **Success Criteria:** End-to-end execution of curriculum Q&A, code grading, and HITL escalation; graceful `'Unable to verify'` fallbacks on tool errors; zero fabricated learner/employer claims.
- **Key Risks & Mitigations:** Code execution risk mitigated by sandboxed builtins and restricted imports; career hallucination risk mitigated by SQLite grounding and mandatory human approval for Tier-1 partners.
- **Assumptions:** Starter CSV provides schema structure and learner rows; local deterministic embeddings allow offline verification alongside OpenAI/LangChain components.
