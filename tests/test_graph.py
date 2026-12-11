"""Offline tests: the whole graph runs against a scripted fake LLM (no API key needed)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_bi.data import build_database  # noqa: E402
from agentic_bi.graph import ask  # noqa: E402
from agentic_bi.tools import Database, SQLGuardError, check_read_only, execute_tool  # noqa: E402
from agentic_bi.trace import AuditLog  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    return Database(build_database(tmp_path_factory.mktemp("d") / "erp.db"))


def text(t):
    return NS(type="text", text=t)


def tool_use(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


def resp(blocks, stop="end_turn"):
    return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=10, output_tokens=5))


class FakeLLM:
    """Plays a script: router, then SQL turns, then analyst. Records every call."""

    def __init__(self, route="data_question", sql_turns=None, analysis=None):
        self.route = route
        self.sql_turns = list(sql_turns or [])
        self.analysis = analysis
        self.calls = []

    def call(self, *, system, messages, tools=None, effort="medium", json_schema=None, max_tokens=16000):
        self.calls.append({"system": system[:30], "tools": bool(tools), "effort": effort})
        if json_schema and "route" in json_schema["properties"]:
            return resp([text(json.dumps({"route": self.route, "reason": "test"}))])
        if tools:
            return self.sql_turns.pop(0)
        return resp([text(json.dumps(self.analysis))])


ANALYSIS = {
    "answer": "Revenue by category is shown below.",
    "key_figures": [{"label": "Top category", "value": "Servers"}],
    "chart": {"kind": "bar", "x": "category", "y": "revenue", "title": "Revenue by category"},
    "caveats": "",
}
GOOD_SQL = ("SELECT p.category, ROUND(SUM(ol.quantity*ol.unit_price*(1-ol.discount_pct)),2) AS revenue "
            "FROM order_lines ol JOIN products p USING(product_id) JOIN sales_orders o USING(order_id) "
            "WHERE o.status <> 'cancelled' GROUP BY p.category ORDER BY revenue DESC")
EMPTY_SQL = "SELECT * FROM sales_orders WHERE order_date < '2000-01-01'"


def test_guard_blocks_writes():
    for bad in ["DELETE FROM customers", "SELECT 1; DROP TABLE customers", "UPDATE products SET unit_price=0",
                "PRAGMA table_info(customers)"]:
        with pytest.raises(SQLGuardError):
            check_read_only(bad)
    assert check_read_only("WITH t AS (SELECT 1) SELECT * FROM t;").startswith("WITH")


def test_tool_errors_are_returned_not_raised(db):
    text_, res, is_err = execute_tool(db, "run_sql", {"sql": "DELETE FROM customers"})
    assert is_err and res is None and text_.startswith("Error")
    assert db.run_sql("SELECT COUNT(*) AS n FROM customers")["rows"] == [[300]]


def test_happy_path_with_validator_retry(db, tmp_path):
    llm = FakeLLM(sql_turns=[
        resp([tool_use("t1", "run_sql", {"sql": EMPTY_SQL})], stop="tool_use"),
        resp([text("done")]),                       # attempt 1 ends with an empty result
        resp([tool_use("t2", "list_tables", {})], stop="tool_use"),
        resp([tool_use("t3", "run_sql", {"sql": GOOD_SQL})], stop="tool_use"),
        resp([text("done")]),                       # attempt 2 succeeds
    ], analysis=ANALYSIS)
    audit = AuditLog(tmp_path / "audit.jsonl")
    out = ask("Revenue by product category?", llm, db, audit, tmp_path)
    assert out["status"] == "answered"
    assert out["sql_attempts"] == 2                 # the validator sent it back once
    assert out["result"]["columns"] == ["category", "revenue"]
    assert out["chart_path"] and Path(out["chart_path"]).exists()
    agents = [e["agent"] for e in audit.events]
    assert agents.count("sql_agent") == 2 and "validator" in agents and "reporter" in agents
    assert (tmp_path / "audit.jsonl").read_text(encoding="utf-8").count("\n") == len(audit.events)
    efforts = {c["effort"] for c in llm.calls}
    assert efforts == {"low", "medium"}


def test_out_of_scope_is_refused(db, tmp_path):
    out = ask("Write me a poem about the sea", FakeLLM(route="out_of_scope"), db, AuditLog(), tmp_path)
    assert out["status"] == "out_of_scope"


def test_gives_up_after_max_attempts(db, tmp_path):
    turns = []
    for _ in range(3):
        turns += [resp([tool_use("x", "run_sql", {"sql": EMPTY_SQL})], stop="tool_use"), resp([text("done")])]
    out = ask("Orders before 2000?", FakeLLM(sql_turns=turns), db, AuditLog(), tmp_path)
    assert out["status"] == "failed" and out["sql_attempts"] == 3



def test_submitted_query_wins_over_later_exploration(db, tmp_path):
    """Regression: the agent kept exploring after its answer; the submitted query must be used, not the last run_sql."""
    llm = FakeLLM(sql_turns=[
        resp([tool_use("t1", "run_sql", {"sql": "SELECT COUNT(*) AS n FROM customers"})], stop="tool_use"),
        resp([tool_use("t2", "submit_answer", {"sql": GOOD_SQL})], stop="tool_use"),
    ], analysis=ANALYSIS)
    out = ask("Revenue by category?", llm, db, AuditLog(tmp_path / "a.jsonl"), tmp_path)
    assert out["result"]["sql"] == GOOD_SQL
    assert sum(c["tools"] for c in llm.calls) == 2   # loop stops right after submit_answer
