# Sprints Curriculum — Agentic RAG & Self-Reflection Loops

## Chunking & Vector Retrieval
Curriculum documents are ingested, split into chunks with a 500-token target window and 50-token overlap, embedded into vector representations, and stored in ChromaDB. Retrieval should target sub-1000ms latency to prevent orchestrator timeouts.

## Self-Reflection Conditional Edge
Instead of trusting the first retrieval pass blindly, the Advisor Agent evaluates whether the retrieved passages sufficiently answer the learner's question. If coverage is weak or ambiguous, a conditional edge routes back to a query-reformulation node before generating the final guidance.
