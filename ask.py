"""Command line:   python ask.py "Which category brings the most revenue?" """
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from agentic_bi.data import build_database  # noqa: E402
from agentic_bi.graph import ask  # noqa: E402
from agentic_bi.llm import make_llm  # noqa: E402
from agentic_bi.tools import Database  # noqa: E402
from agentic_bi.trace import AuditLog  # noqa: E402

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Which product category generated the most revenue overall?"
    db_path = ROOT / "data" / "erp.db"
    if not db_path.exists():
        build_database(db_path)
    audit = AuditLog(ROOT / "reports" / "audit.jsonl")
    out = ask(question, make_llm(), Database(db_path), audit, ROOT / "reports")
    print(out.get("report_md", out.get("answer")))
    print("\nTrace:", " -> ".join(e["agent"] for e in audit.events if e["agent"] != "tool"))
