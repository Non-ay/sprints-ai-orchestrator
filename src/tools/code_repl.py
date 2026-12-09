"""Sandboxed Python REPL execution tool for grading Sprints learner code.

Maps to the Sprints curriculum module on Automated Python Assessment, Safe Code
Execution, and Runtime Error / Output Capture.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import signal
from typing import Any

from langchain_core.tools import tool

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _blocked_import(*args: Any, **kwargs: Any) -> Any:
    raise PermissionError("Importing modules is disabled inside the Sprints sandboxed REPL.")


def execute_sandboxed_python(code: str, timeout_seconds: int = 3) -> dict[str, Any]:
    """Execute learner Python code inside a restricted namespace with stdout/error capture.

    Returns a structured dict. On unexpected runtime/system failure, includes a
    clear error flag so callers can return 'Unable to verify' when required.
    """
    safe_globals: dict[str, Any] = {
        "__builtins__": {**SAFE_BUILTINS, "__import__": _blocked_import},
    }
    local_ns: dict[str, Any] = {}
    stdout_buf = io.StringIO()

    def _timeout_handler(signum: int, frame: Any) -> None:
        raise TimeoutError(f"Execution exceeded {timeout_seconds}s sandbox limit.")

    use_alarm = hasattr(signal, "SIGALRM") and timeout_seconds > 0
    old_handler = None
    if use_alarm:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(timeout_seconds)

    try:
        with contextlib.redirect_stdout(stdout_buf):
            exec(code, safe_globals, local_ns)
        return {
            "ok": True,
            "stdout": stdout_buf.getvalue().strip(),
            "error": None,
            "variables": {
                k: repr(v)
                for k, v in local_ns.items()
                if not k.startswith("_") and not callable(v)
            },
        }
    except Exception as exc:
        return {
            "ok": False,
            "stdout": stdout_buf.getvalue().strip(),
            "error": f"{type(exc).__name__}: {exc}",
            "variables": {},
        }
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


@tool
def run_sandboxed_python_code(code: str) -> str:
    """Execute a Python snippet in a restricted Sprints grading sandbox and return output/errors."""
    result = execute_sandboxed_python(code)
    if result["ok"]:
        out = result["stdout"] or "<no stdout>"
        return f"EXECUTION_OK | STDOUT: {out}"
    return f"Unable to verify (REPL execution error: {result['error']})"
