r"""The multi-agent workflow, orchestrated with LangGraph.

    START -> router --(data question)--> sql_agent -> validator --ok--> analyst -> reporter -> END
                    \--(out of scope)--> refuse -> END        \--retry (max 2)--> sql_agent
                                                               \--give up------> fail -> END

* router     : Claude classifies the request (structured JSON output)
* sql_agent  : Claude explores the schema and writes SQL through tools (list/describe/run, read-only)
* validator  : deterministic checks; sends precise feedback back to the SQL agent when a check fails
* analyst    : Claude turns the result table into an answer, key figures and a chart spec (JSON)
* reporter   : deterministic chart + markdown report
Every step is written to the audit log.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import LLM, json_of, text_of
from .tools import TOOL_DEFINITIONS, Database, execute_tool
from .trace import AuditLog

MAX_SQL_ATTEMPTS = 3
MAX_TOOL_TURNS = 10

GLOSSARY = """Business definitions (the company's semantic layer; always use them):
- Revenue = SUM(order_lines.quantity * order_lines.unit_price * (1 - order_lines.discount_pct)) over orders whose status is not 'cancelled'.
- Gross margin = revenue - SUM(order_lines.quantity * products.unit_cost) over the same lines. Margin rate = gross margin / revenue.
- An invoice is unpaid when paid_date IS NULL. It is overdue when unpaid and due_date < '2026-12-01'.
- Days to pay = julianday(paid_date) - julianday(invoice_date), for paid invoices.
- The data runs from 2025-01-01 to 2026-11-30. "This year" means 2026, "last year" 2025. Dates are ISO text: use strftime('%Y', ...) / strftime('%Y-%m', ...).
- Amounts are in TND. Round money to 2 decimals in the final query."""


class State(TypedDict, total=False):
    question: str
    route: str
    route_reason: str
    sql_attempts: int
    feedback: str
    result: dict | None
    issues: list[str]
    analysis: dict
    chart_path: str | None
    report_md: str
    answer: str
    status: str


ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["data_question", "out_of_scope"]},
        "reason": {"type": "string"},
    },
    "required": ["route", "reason"],
    "additionalProperties": False,
}

ANALYST_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "2-4 sentences answering the question with the key numbers"},
        "key_figures": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "value": {"type": "string"}},
                "required": ["label", "value"],
                "additionalProperties": False,
            },
        },
        "chart": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["bar", "line", "none"]},
                "x": {"type": "string", "description": "column name for the x axis, or empty"},
                "y": {"type": "string", "description": "numeric column for the y axis, or empty"},
                "title": {"type": "string"},
            },
            "required": ["kind", "x", "y", "title"],
            "additionalProperties": False,
        },
        "caveats": {"type": "string", "description": "limits of the answer, or empty"},
    },
    "required": ["answer", "key_figures", "chart", "caveats"],
    "additionalProperties": False,
}


def build_graph(llm: LLM, db: Database, audit: AuditLog, out_dir: str | Path = "reports"):
    out_dir = Path(out_dir)

    # ------------------------------------------------------------------ router
    def router(state: State) -> dict:
        with audit.step("router") as log:
            resp = llm.call(
                system=(
                    "You route requests for a BI assistant connected to a company's ERP sales database "
                    "(customers, products, sales orders, order lines, invoices). "
                    "Answer 'data_question' if the request can be answered from that data, else 'out_of_scope'."
                ),
                messages=[{"role": "user", "content": state["question"]}],
                effort="low",
                json_schema=ROUTER_SCHEMA,
                max_tokens=2000,
            )
            out = json_of(resp)
            log.update(route=out["route"])
        return {"route": out["route"], "route_reason": out["reason"], "sql_attempts": 0, "feedback": ""}

    # --------------------------------------------------------------- sql agent
    def sql_agent(state: State) -> dict:
        attempt = state.get("sql_attempts", 0) + 1
        user = state["question"]
        if state.get("feedback"):
            user += f"\n\nYour previous answer was rejected by the validator: {state['feedback']}\nFix it."
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        system = (
            "You are the SQL agent of a BI assistant. Explore the schema with the tools, then write ONE SQLite "
            "query that answers the question. Test queries with run_sql, then call submit_answer exactly once with "
            "the final query: that result is the answer. Return readable column names (aliases). Never invent columns.\n\n"
            + GLOSSARY
        )
        last_ok: dict | None = None      # fallback: last successful run_sql
        submitted: dict | None = None    # the query the agent explicitly submitted
        tool_calls = 0
        with audit.step("sql_agent", attempt=attempt) as log:
            for _ in range(MAX_TOOL_TURNS):
                resp = llm.call(system=system, messages=messages, tools=TOOL_DEFINITIONS, effort="medium")
                if resp.stop_reason != "tool_use":
                    break
                messages.append({"role": "assistant", "content": resp.content})
                results = []
                for block in resp.content:
                    if block.type != "tool_use":
                        continue
                    tool_calls += 1
                    text, res, is_err = execute_tool(db, block.name, dict(block.input))
                    if res is not None:
                        if block.name == "submit_answer":
                            submitted = res
                        else:
                            last_ok = res
                    audit.record("tool", name=block.name, is_error=is_err,
                                 sql=block.input.get("sql"))
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": text, "is_error": is_err})
                messages.append({"role": "user", "content": results})
                if submitted:
                    break
            final = submitted or last_ok
            log.update(tool_calls=tool_calls, submitted=submitted is not None, sql=(final or {}).get("sql"))
        return {"result": final, "sql_attempts": attempt}

    # --------------------------------------------------------------- validator
    def validator(state: State) -> dict:
        res = state.get("result")
        issues = []
        if not res:
            issues.append("No successful query: submit your final query with submit_answer.")
        else:
            if not res["rows"]:
                issues.append(f"The query returned no rows: {res['sql']}. Check filters, date formats and joins.")
            if res["truncated"]:
                issues.append("The result has more than 200 rows: aggregate or add ORDER BY ... LIMIT.")
            if any(c.lower().startswith(("count(", "sum(", "avg(", "round(")) for c in res["columns"]):
                issues.append("Give every computed column a readable alias.")
        with audit.step("validator") as log:
            log.update(issues=issues)
        return {"issues": issues, "feedback": " ".join(issues)}

    def after_validation(state: State) -> str:
        if not state["issues"]:
            return "analyst"
        # Alias-only issues are cosmetic: accept rather than spend another round.
        if state.get("result") and all("alias" in i for i in state["issues"]):
            return "analyst"
        return "sql_agent" if state["sql_attempts"] < MAX_SQL_ATTEMPTS else "fail"

    # ----------------------------------------------------------------- analyst
    def analyst(state: State) -> dict:
        res = state["result"]
        table = {"columns": res["columns"], "rows": res["rows"][:60], "total_rows": len(res["rows"])}
        with audit.step("analyst") as log:
            resp = llm.call(
                system=(
                    "You are the analyst of a BI assistant. Using ONLY the result table, answer the business "
                    "question precisely, with the exact figures from the table (TND). Do not invent numbers. "
                    "Propose a chart only if it helps (x and y must be column names of the table)."
                ),
                messages=[{"role": "user", "content": json.dumps(
                    {"question": state["question"], "sql": res["sql"], "result": table}, default=str)}],
                effort="medium",
                json_schema=ANALYST_SCHEMA,
                max_tokens=4000,
            )
            out = json_of(resp)
            log.update(chart=out["chart"]["kind"])
        return {"analysis": out}

    # ---------------------------------------------------------------- reporter
    def reporter(state: State) -> dict:
        from .report import render_report
        with audit.step("reporter") as log:
            md, chart = render_report(state["question"], state["result"], state["analysis"], out_dir, audit.run_id)
            log.update(chart_path=chart)
        return {"report_md": md, "chart_path": chart, "answer": state["analysis"]["answer"], "status": "answered"}

    def refuse(state: State) -> dict:
        audit.record("refuse", reason=state.get("route_reason"))
        msg = ("This assistant only answers questions about the ERP sales data "
               f"(customers, products, orders, invoices). Reason: {state.get('route_reason', '')}")
        return {"answer": msg, "report_md": msg, "status": "out_of_scope"}

    def fail(state: State) -> dict:
        audit.record("fail", issues=state.get("issues"))
        msg = "I could not produce a reliable answer: " + " ".join(state.get("issues", []))
        return {"answer": msg, "report_md": msg, "status": "failed"}

    g = StateGraph(State)
    for name, fn in [("router", router), ("sql_agent", sql_agent), ("validator", validator),
                     ("analyst", analyst), ("reporter", reporter), ("refuse", refuse), ("fail", fail)]:
        g.add_node(name, fn)
    g.add_edge(START, "router")
    g.add_conditional_edges("router", lambda s: "sql_agent" if s["route"] == "data_question" else "refuse",
                            {"sql_agent": "sql_agent", "refuse": "refuse"})
    g.add_edge("sql_agent", "validator")
    g.add_conditional_edges("validator", after_validation,
                            {"analyst": "analyst", "sql_agent": "sql_agent", "fail": "fail"})
    g.add_edge("analyst", "reporter")
    for terminal in ("reporter", "refuse", "fail"):
        g.add_edge(terminal, END)
    return g.compile()


def ask(question: str, llm: LLM, db: Database, audit: AuditLog | None = None, out_dir: str | Path = "reports") -> State:
    audit = audit or AuditLog()
    graph = build_graph(llm, db, audit, out_dir)
    return graph.invoke({"question": question})


__all__ = ["build_graph", "ask", "State", "text_of"]
