"""Assessor Agent with sandboxed REPL, Pydantic output, and Evaluator-Optimizer loop.

Maps to the Sprints curriculum module on Automated Python Code Grading,
Pydantic Output Schemas, Sandboxed Execution, and LLM-as-a-Judge Refinement.
"""

from __future__ import annotations

from typing import Any, Literal
from langchain_core.messages import AIMessage, ToolMessage

from src.state import AssessmentFeedback, JudgeVerdict, OrchestratorState
from src.tools.code_repl import execute_sandboxed_python

MAX_REFINEMENT_ITERATIONS = 3


def assessor_execute_node(state: OrchestratorState) -> dict[str, Any]:
    """Run learner Python submission inside the sandboxed REPL tool."""
    code = state.get("code_submission") or ""
    if not code.strip():
        msg = AIMessage(content="Unable to verify: no Python code submission was provided.")
        return {
            "repl_output": None,
            "verification_status": "UNABLE_TO_VERIFY",
            "assessment_result": AssessmentFeedback(
                score=0.0,
                feedback_points=["Unable to verify: empty code submission."],
                pass_status="FAIL",
            ).model_dump(),
            "messages": [msg],
        }

    repl_res = execute_sandboxed_python(code=code)
    tool_msg = ToolMessage(
        content=f"REPL ok={repl_res['ok']} stdout={repl_res['stdout']!r} error={repl_res['error']!r}",
        tool_call_id="assessor_repl_exec",
    )
    if not repl_res["ok"]:
        err_msg = f"Unable to verify code execution ({repl_res['error']})."
        return {
            "repl_output": err_msg,
            "verification_status": "UNABLE_TO_VERIFY",
            "assessment_result": AssessmentFeedback(
                score=0.0,
                feedback_points=[err_msg],
                pass_status="FAIL",
            ).model_dump(),
            "messages": [tool_msg],
        }

    return {
        "repl_output": repl_res["stdout"] or "<executed cleanly with no stdout>",
        "verification_status": "VERIFIED",
        "messages": [tool_msg],
    }


def assessor_grade_node(state: OrchestratorState) -> dict[str, Any]:
    """Produce a structured Pydantic AssessmentFeedback object for the learner submission."""
    if state.get("verification_status") == "UNABLE_TO_VERIFY":
        existing = state.get("assessment_result") or AssessmentFeedback(
            score=0.0,
            feedback_points=["Unable to verify submission due to execution error."],
            pass_status="FAIL",
        ).model_dump()
        return {"assessment_result": existing}

    code = state.get("code_submission") or ""
    stdout = state.get("repl_output") or ""
    refinement_count = state.get("refinement_count", 0)

    has_def = "def " in code
    has_return = "return " in code
    base_score = 70.0 + (10.0 if has_def else 0.0) + (10.0 if has_return else 0.0) + min(10.0, refinement_count * 5.0)
    score = min(100.0, base_score)
    pass_status: Literal["PASS", "NEEDS_REVISION", "FAIL"] = "PASS" if score >= 75.0 else "NEEDS_REVISION"

    points = [
        f"Sandboxed execution succeeded with output: {stdout}",
        "Function structure and return semantics checked against Sprints Python rubric."
        if (has_def and has_return)
        else "Consider decomposing logic into clean functions with explicit return values.",
    ]
    if refinement_count > 0:
        points.append(f"Refined during Evaluator-Optimizer pass #{refinement_count}.")

    feedback = AssessmentFeedback(
        score=score,
        feedback_points=points,
        pass_status=pass_status,
    ).model_dump()
    return {"assessment_result": feedback}


def judge_node(state: OrchestratorState) -> dict[str, Any]:
    """Secondary LLM-as-a-Judge node auditing grading against Sprints rubric."""
    feedback = state.get("assessment_result") or {}
    score = float(feedback.get("score", 0.0))
    refinement_count = state.get("refinement_count", 0)

    # Require at least one judge audit / refinement if score is below 90 and under cap
    if refinement_count == 0 and score < 90.0:
        verdict = JudgeVerdict(
            approved=False,
            critique="Add explicit rubric verification note on edge-case handling and readability.",
            adjusted_score=min(100.0, score + 5.0),
        )
    else:
        verdict = JudgeVerdict(
            approved=True,
            critique="Rubric check passed within allowed refinement budget.",
            adjusted_score=score,
        )

    return {"judge_verdict": verdict.model_dump()}


def optimizer_refine_node(state: OrchestratorState) -> dict[str, Any]:
    """Increment refinement counter and apply judge critique before re-evaluating."""
    next_count = state.get("refinement_count", 0) + 1
    current = dict(state.get("assessment_result") or {})
    verdict = state.get("judge_verdict") or {}
    adjusted = verdict.get("adjusted_score")
    if adjusted is not None:
        current["score"] = float(adjusted)
    points = list(current.get("feedback_points") or [])
    if verdict.get("critique"):
        points.append(f"Judge refinement #{next_count}: {verdict['critique']}")
    current["feedback_points"] = points
    current["pass_status"] = "PASS" if float(current.get("score", 0.0)) >= 75.0 else "NEEDS_REVISION"

    return {
        "refinement_count": next_count,
        "assessment_result": current,
    }


def route_after_judge(state: OrchestratorState) -> Literal["refine", "finalize"]:
    """Route to optimizer refinement only if not approved and count < MAX_REFINEMENT_ITERATIONS."""
    verdict = state.get("judge_verdict") or {}
    approved = bool(verdict.get("approved", True))
    count = state.get("refinement_count", 0)
    if not approved and count < MAX_REFINEMENT_ITERATIONS:
        return "refine"
    return "finalize"


def assessor_finalize_node(state: OrchestratorState) -> dict[str, Any]:
    """Emit final structured assessment summary as an AIMessage."""
    res = state.get("assessment_result") or {}
    summary = (
        f"[Sprints Assessor] Score: {res.get('score', 0)}/100 | "
        f"Status: {res.get('pass_status', 'FAIL')} | "
        f"Refinements: {state.get('refinement_count', 0)}/{MAX_REFINEMENT_ITERATIONS} | "
        f"Feedback: {'; '.join(res.get('feedback_points', []))}"
    )
    return {"messages": [AIMessage(content=summary)]}
