"""Streamlit chat UI.   streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from agentic_bi.data import build_database  # noqa: E402
from agentic_bi.graph import ask  # noqa: E402
from agentic_bi.llm import make_llm  # noqa: E402
from agentic_bi.tools import Database  # noqa: E402
from agentic_bi.trace import AuditLog  # noqa: E402

st.set_page_config(page_title="Agentic BI Assistant", layout="wide")
st.title("Agentic BI Assistant")
st.caption("LangGraph multi-agent system over a synthetic ERP sales database (router · SQL agent · validator · analyst · reporter)")

db_path = ROOT / "data" / "erp.db"
if not db_path.exists():
    build_database(db_path)


@st.cache_resource
def resources():
    return Database(db_path), make_llm()


db, llm = resources()
examples = ["Which product category generated the most revenue overall?", "Show monthly revenue for 2026.",
            "What is the total amount of overdue unpaid invoices?", "Who are the top 5 customers by revenue?"]
question = st.chat_input("Ask a question about sales, customers, products or invoices")
with st.sidebar:
    st.subheader("Examples")
    for ex in examples:
        if st.button(ex):
            question = ex

if question:
    st.chat_message("user").write(question)
    audit = AuditLog(ROOT / "reports" / "audit.jsonl")
    with st.spinner("Agents at work..."):
        out = ask(question, llm, db, audit, ROOT / "reports")
    with st.chat_message("assistant"):
        st.markdown(out.get("answer", ""))
        a = out.get("analysis") or {}
        if a.get("key_figures"):
            st.table(pd.DataFrame(a["key_figures"]))
        if out.get("chart_path"):
            st.image(out["chart_path"])
        if out.get("result"):
            with st.expander("SQL and result table"):
                st.code(out["result"]["sql"], language="sql")
                st.dataframe(pd.DataFrame(out["result"]["rows"], columns=out["result"]["columns"]))
        with st.expander("Agent trace (audit log)"):
            st.dataframe(pd.DataFrame(audit.events).drop(columns=["run_id"], errors="ignore"))
