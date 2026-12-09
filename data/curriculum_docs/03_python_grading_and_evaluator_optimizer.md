# Sprints Technical Assessment — Sandboxed Execution & Evaluator-Optimizer

## Sandboxed Python REPL Grading
Learner Python submissions are executed in an isolated/sandboxed REPL runner that captures standard output (`stdout`), return values, or runtime exceptions/timeouts without exposing the host system.

## Pydantic Output Schemas & LLM-as-a-Judge
The Assessor Agent produces structured feedback matching a Pydantic schema (`score`, `feedback_points`, `pass_status`). A secondary 'LLM as a Judge' node audits alignment against an explicit grading rubric and requests refinement if gaps remain, halting strictly after at most 3 refinement iterations.
