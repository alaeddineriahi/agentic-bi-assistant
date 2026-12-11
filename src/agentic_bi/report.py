"""Deterministic reporter: chart (matplotlib) + markdown report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _chart(result: dict, spec: dict, path: Path) -> str | None:
    kind, x, y = spec.get("kind"), spec.get("x"), spec.get("y")
    cols = result["columns"]
    if kind == "none" or x not in cols or y not in cols:
        return None
    xi, yi = cols.index(x), cols.index(y)
    rows = [r for r in result["rows"] if isinstance(r[yi], (int, float))][:30]
    if len(rows) < 2:
        return None
    xs, ys = [str(r[xi]) for r in rows], [r[yi] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    if kind == "line":
        ax.plot(xs, ys, marker="o", color="#2563eb")
    else:
        ax.bar(xs, ys, color="#2563eb")
    ax.set_title(spec.get("title") or "")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def render_report(question: str, result: dict, analysis: dict, out_dir: Path, run_id: str) -> tuple[str, str | None]:
    chart = _chart(result, analysis.get("chart", {}), out_dir / f"chart_{run_id}.png")
    lines = [f"## {question}", "", analysis["answer"], ""]
    if analysis.get("key_figures"):
        lines += ["| Indicator | Value |", "|---|---|"]
        lines += [f"| {k['label']} | {k['value']} |" for k in analysis["key_figures"]]
        lines.append("")
    if chart:
        lines += [f"![chart]({Path(chart).name})", ""]
    if analysis.get("caveats"):
        lines += [f"*Caveats: {analysis['caveats']}*", ""]
    lines += ["<details><summary>SQL</summary>", "", "```sql", result["sql"], "```", "</details>"]
    return "\n".join(lines), chart
