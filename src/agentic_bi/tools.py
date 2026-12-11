"""Database tools the SQL agent can call. Read-only by construction."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MAX_ROWS = 200
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger)\b",
    re.IGNORECASE,
)


class SQLGuardError(ValueError):
    """Raised when a query is not a single read-only SELECT."""


def check_read_only(sql: str) -> str:
    """Return the cleaned query, or raise SQLGuardError."""
    q = sql.strip().rstrip(";").strip()
    if ";" in q:
        raise SQLGuardError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        raise SQLGuardError("Only SELECT (or WITH ... SELECT) queries are allowed.")
    if _FORBIDDEN.search(q):
        raise SQLGuardError("The query contains a write or admin keyword.")
    return q


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

    def _connect(self) -> sqlite3.Connection:
        # mode=ro: SQLite itself refuses any write, a second safety net behind check_read_only
        return sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)

    def list_tables(self) -> list[str]:
        with self._connect() as con:
            return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

    def describe_table(self, table: str) -> str:
        if table not in self.list_tables():
            raise ValueError(f"Unknown table '{table}'. Tables: {', '.join(self.list_tables())}")
        with self._connect() as con:
            ddl = con.execute("SELECT sql FROM sqlite_master WHERE name=?", (table,)).fetchone()[0]
            sample = con.execute(f'SELECT * FROM "{table}" LIMIT 3').fetchall()
        return f"{ddl}\n-- sample rows: {sample}"

    def run_sql(self, sql: str) -> dict:
        q = check_read_only(sql)
        with self._connect() as con:
            cur = con.execute(q)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(MAX_ROWS + 1)
        truncated = len(rows) > MAX_ROWS
        return {"sql": q, "columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS]], "truncated": truncated}


TOOL_DEFINITIONS = [
    {
        "name": "list_tables",
        "description": "List the tables of the ERP sales database.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
    {
        "name": "describe_table",
        "description": "Return the CREATE TABLE statement (with column comments) and 3 sample rows of one table.",
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Exact table name"}},
            "required": ["table"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "run_sql",
        "description": (
            "Run ONE read-only SQLite SELECT query and return columns and up to 200 rows. "
            "Use it to explore and to test queries. It does NOT submit an answer."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "A single SQLite SELECT statement"}},
            "required": ["sql"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "submit_answer",
        "description": (
            "Submit the FINAL query that answers the user's question. It is run and its result is passed "
            "to the analyst. Call it exactly once, when you are done exploring."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"sql": {"type": "string", "description": "The final SQLite SELECT statement"}},
            "required": ["sql"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def execute_tool(db: Database, name: str, args: dict) -> tuple[str, dict | None, bool]:
    """Run a tool. Returns (text for the model, structured result if run_sql succeeded, is_error)."""
    try:
        if name == "list_tables":
            return ", ".join(db.list_tables()), None, False
        if name == "describe_table":
            return db.describe_table(str(args.get("table", ""))), None, False
        if name in ("run_sql", "submit_answer"):
            res = db.run_sql(str(args.get("sql", "")))
            preview = res["rows"][:20]
            text = f"columns={res['columns']}\nrows (first {len(preview)} of {len(res['rows'])}{'+' if res['truncated'] else ''}): {preview}"
            return text, res, False
        return f"Unknown tool {name}", None, True
    except (SQLGuardError, sqlite3.Error, ValueError) as e:
        return f"Error: {e}", None, True
