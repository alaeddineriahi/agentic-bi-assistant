# Agentic BI Assistant: multi-agent orchestration with LangGraph

Ask a business question in plain language; a team of LLM agents explores an ERP sales database, writes and checks the SQL, analyses the result and produces a short report with a chart. Every step is logged for audit.

```
question ─► Router ─► SQL agent ⇄ Validator ─► Analyst ─► Reporter ─► answer + chart + SQL
              │        tools: list_tables,       │
              │        describe_table, run_sql,  └─ 3 failed attempts ─► "no reliable answer"
              │        submit_answer
              └─ out of scope ─► polite refusal
```

| Agent | Role | How |
|---|---|---|
| **Router** | Is this a data question or out of scope? | LLM, structured JSON output, low effort |
| **SQL agent** | Explores the schema, tests queries, then submits one final query | LLM tool-use loop over 4 tools (max 10 turns) |
| **Validator** | Empty result, too many rows, no successful query… | Deterministic checks; sends precise feedback back to the SQL agent (max 3 attempts) |
| **Analyst** | Answer, key figures, chart spec, caveats | LLM, structured JSON output, uses only the result table |
| **Reporter** | Chart + markdown report | Deterministic (matplotlib) |

## Governance built in
- **Read-only by construction:** a guard accepts only one `SELECT`/`WITH` statement (no write or admin keyword), **and** the SQLite file is opened in read-only mode, a second safety net.
- **Semantic layer:** revenue, gross margin, overdue invoices and days-to-pay are defined once in the prompt, so every agent computes them the same way.
- **Audit trail:** one JSON line per step (agent, status, duration, SQL, tool calls, issues) in `reports/audit.jsonl`, also shown in the UI.
- **Bounded loops:** max tool turns per attempt and max validation retries; failures end in an explicit "no reliable answer" rather than a guess.

## Provider-agnostic
The graph talks to one small interface (`call(system, messages, tools, effort, json_schema)`), with two backends:
- **Google Gemini** (`google-genai`), the default when a Gemini key is set. The adapter replays Gemini's signed tool calls ("thought signatures") unchanged, and retries on rate limits and overloads.
- **Anthropic Claude** (`anthropic` SDK), with server-side refusal fallbacks.

## Data
A **synthetic** ERP sales database (simplified, Sage X3-like schema) generated with a fixed seed: 300 customers in 10 Tunisian governorates, 80 products in 5 categories, 4,000 sales orders (Jan 2025 to Nov 2026), order lines with discounts, and invoices with due and payment dates. No real company data.

## Evaluation
`eval/questions.json` has 12 business questions (revenue, top customers, margin rate, overdue invoices, monthly trend, segments, sales reps…), each with a hand-written reference query. A question passes when every value of the reference result is found in the agent's final result (numbers to 0.1; row order checked first, then any order; extra columns allowed).

### Results (model `gemini-3.5-flash-lite`, free tier, 11 Dec 2026)

| Run | Execution accuracy | Notes |
|---|---|---|
| 1 | 11 / 12 | q12 failed: the agent found the right query, then kept exploring, and the *last* query it ran was taken as the answer |
| 2, after the fix below | **12 / 12** | every question answered on the first SQL attempt; 95 LLM calls, about 91k input / 14k output tokens, median 33 s per question |

**The fix:** the SQL agent now has an explicit `submit_answer` tool. Exploration queries (`run_sql`) no longer count as the answer; the loop ends as soon as a query is submitted. A regression test covers it. In run 2, 11 of 12 answers came through `submit_answer`; one fell back to the last successful `run_sql`.

**Limits, honestly:** 12 questions is a small test set on synthetic data whose schema the semantic layer describes well. It shows the orchestration works end to end, not that it would reach this score on a real ERP. Full per-question results: `reports/eval_results.json`.

## Run it
```bash
pip install -r requirements.txt
# put GEMINI_API_KEY=... in a .env file (ignored by Git), or set ANTHROPIC_API_KEY for Claude
python ask.py "Which product category generated the most revenue overall?"
streamlit run app.py            # chat UI with chart, SQL and agent trace
python eval/run_eval.py         # 12-question evaluation
pytest -q                       # offline tests with a scripted fake LLM (no key needed)
```

## Tests
The offline tests run the **whole graph** against a scripted fake LLM: the happy path with one validator retry, refusal of an out-of-scope request, giving up after 3 failed attempts, the read-only SQL guard, and the evaluation matcher.

## Stack
Python · LangGraph · Google Gemini / Anthropic Claude · SQLite · pandas · matplotlib · Streamlit · pytest
