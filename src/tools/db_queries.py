"""SQLite database tool for querying Sprints learner progress, EGP salary, and employers.

Maps to the Sprints curriculum module on Database-Grounded Career Advising,
Learner Readiness Tracking, and Hallucination Prevention.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.tools import tool

DEFAULT_CSV_PATH = Path("./data/sprints_learner_db.csv")
DEFAULT_DB_PATH = Path("./data/sprints_learner_db.sqlite")
TABLE_NAME = "sprints_learner_db"


def init_sqlite_from_csv(
    csv_path: str | Path = DEFAULT_CSV_PATH,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> Path:
    """Load sprints_learner_db.csv into a SQLite database table."""
    csv_file = Path(csv_path)
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_file)
    with sqlite3.connect(str(db_file)) as conn:
        df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    return db_file


def fetch_learner_record(
    learner_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    csv_path: str | Path = DEFAULT_CSV_PATH,
) -> dict[str, Any]:
    """Query a learner record by learner_id from SQLite.

    Raises RuntimeError if the database query fails so callers can trigger
    graceful `'Unable to verify'` fallback behavior.
    """
    db_file = Path(db_path)
    try:
        if not db_file.exists() and Path(csv_path).exists():
            init_sqlite_from_csv(csv_path=csv_path, db_path=db_file)
        with sqlite3.connect(str(db_file)) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                f"SELECT * FROM {TABLE_NAME} WHERE UPPER(learner_id) = UPPER(?)",
                (learner_id.strip(),),
            )
            row = cur.fetchone()
            if row is None:
                return {"found": False, "record": None}
            return {"found": True, "record": dict(row)}
    except Exception as exc:
        raise RuntimeError(f"SQLite query failed for {learner_id}: {exc}") from exc


@tool
def query_sprints_learner_db(learner_id: str) -> str:
    """Look up a Sprints learner's completed modules, Python score, target salary (EGP), and employers."""
    try:
        res = fetch_learner_record(learner_id=learner_id)
    except Exception:
        return f"Unable to verify learner record for {learner_id} due to a database error."

    if not res["found"] or not res["record"]:
        return f"Unable to verify: no learner record found for ID '{learner_id}'."

    rec = res["record"]
    return (
        f"Learner {rec['learner_id']} ({rec['name']}): Track={rec['bootcamp_track']}, "
        f"Completed Modules={rec['completed_modules']}, Python Score={rec['python_assignment_score']}, "
        f"Target Salary={rec['target_salary_egp']} EGP, Preferred Employers={rec['preferred_employers']}, "
        f"Readiness Status={rec['readiness_status']}."
    )
