# Sprints Career Services — Learner Database & Placement Guardrails

## Learner Database Schema (`sprints_learner_db`)
The learner database tracks `learner_id`, `name`, `bootcamp_track`, `completed_modules`, `python_assignment_score`, `target_salary_egp`, `preferred_employers`, and `readiness_status`.

## Grounding & Fallback Rules
Agents must never fabricate learner metrics or employer openings. If SQLite or REPL execution raises an exception, the system returns a structured `'Unable to verify'` fallback payload rather than guessing. Tier-1 partner placement recommendations require explicit HITL human sign-off.
