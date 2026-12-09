# Sprints Advanced Agentic AI Bootcamp — LangGraph State & Checkpointing

## Overview
In LangGraph, multi-agent systems are modeled as stateful directed graphs (`StateGraph`). The global state is typically defined as a `TypedDict` with explicit reducers (such as `Annotated[list[BaseMessage], add_messages]`) so messages accumulate cleanly across graph turns.

## Checkpointing with MemorySaver
`MemorySaver` persists graph checkpoints per `thread_id` in memory during a session. By passing `{"configurable": {"thread_id": learner_thread_id}}`, each Sprints learner maintains isolated multi-turn context across curriculum Q&A, Python assessments, and placement reviews.

## Human-in-the-Loop (HITL) with `interrupt`
When an action carries high organizational or career risk—such as recommending a learner for placement at a Tier-1 partner like Fawry—the graph invokes LangGraph's `interrupt()` primitive to pause execution cleanly and await human reviewer approval before resuming (`Command(resume=...)`).
