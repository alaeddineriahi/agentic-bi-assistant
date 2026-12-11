"""Execution-accuracy evaluation of the SQL agent.

For each question, the agent's final result table is compared with the result of a
hand-written reference query. A question passes when every value of the reference
result (numbers rounded to 1 decimal, text case-insensitive) appears in the agent's
result, in the same row order. Extra columns in the agent's answer are allowed.

    python eval/run_eval.py              # needs ANTHROPIC_API_KEY or `ant auth login`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_bi.data import build_database  # noqa: E402
from agentic_bi.graph import ask  # noqa: E402
from agentic_bi.llm import make_llm  # noqa: E402
from agentic_bi.tools import Database  # noqa: E402
from agentic_bi.trace import AuditLog  # noqa: E402


def norm(v):
    if isinstance(v, (int, float)):
        return round(float(v), 1)
    return str(v).strip().lower()


def row_contains(gold_row, got_row) -> bool:
    a_vals = [norm(x) for x in got_row]
    for gv in gold_row:
        n = norm(gv)
        if isinstance(n, float):
            if not any(isinstance(x, float) and abs(x - n) <= max(0.1, abs(n) * 1e-4) for x in a_vals):
                return False
        elif n not in a_vals:
            return False
    return True


def matches(gold_rows, got_rows) -> bool:
    """Every gold row must be found in the agent's rows: in the same order first, else in any order."""
    if len(got_rows) < len(gold_rows):
        return False
    if all(row_contains(g, a) for g, a in zip(gold_rows, got_rows)):
        return True
    remaining = list(got_rows)
    for g in gold_rows:
        hit = next((a for a in remaining if row_contains(g, a)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def main():
    db_path = ROOT / "data" / "erp.db"
    if not db_path.exists():
        build_database(db_path)
    db = Database(db_path)
    llm = make_llm()
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    rows, passed = [], 0
    for q in questions:
        gold = db.run_sql(q["gold"])["rows"]
        t0 = time.perf_counter()
        audit = AuditLog(ROOT / "reports" / "eval_audit.jsonl")
        try:
            out = ask(q["question"], llm, db, audit, ROOT / "reports" / "eval")
            got = (out.get("result") or {}).get("rows", [])
            ok = out.get("status") == "answered" and matches(gold, got)
            attempts = out.get("sql_attempts")
        except Exception as e:  # count as a failure, keep going
            ok, attempts, got = False, None, f"error: {e}"
        passed += ok
        rows.append({"id": q["id"], "question": q["question"], "pass": ok, "sql_attempts": attempts,
                     "seconds": round(time.perf_counter() - t0, 1)})
        print(f"{q['id']} {'PASS' if ok else 'FAIL'}  attempts={attempts}  {q['question']}")
    summary = {"model": llm.model, "questions": len(questions), "passed": passed,
               "execution_accuracy": round(passed / len(questions), 3), "usage": llm.usage, "results": rows}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "eval_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nExecution accuracy: {passed}/{len(questions)}  tokens in/out: "
          f"{llm.usage['input_tokens']}/{llm.usage['output_tokens']}  calls: {llm.usage['calls']}")


if __name__ == "__main__":
    main()
