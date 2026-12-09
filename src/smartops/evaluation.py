"""Evaluation: retrieval alone (no LLM, free) and the full multi-agent pipeline (uses the LLM)."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

import yaml

from .agents import REFUSAL
from .config import ROOT, Settings
from .docs import load_chunks
from .retrieval import Retriever

QUESTIONS = ROOT / "eval" / "questions.yaml"
RUNS = ROOT / "outputs" / "runs"


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _pages(q: dict) -> set[tuple[str, int]]:
    out = set()
    for p in q.get("pages") or []:
        doc, page = p.split(":")
        out.add((doc, int(page)))
    return out


# ---------------------------------------------------------------- retrieval only
def retrieval_eval(settings: Settings, retriever: Retriever | None = None, k: int = 5) -> dict:
    """Page-level recall@k and MRR for vector, BM25 and hybrid (RRF) retrieval on every question
    that has a source page. No LLM calls."""
    retriever = retriever or Retriever(load_chunks(settings.sops_dir), settings)
    qs = [q for q in load_questions() if q.get("pages")]
    report = {}
    for mode in ("vector", "bm25", "hybrid"):
        hits, rr = 0, 0.0
        misses = []
        for q in qs:
            ranked = [(h.chunk.doc, h.chunk.page) for h in retriever.search(q["question"], mode=mode, k=k)]
            want = _pages(q)
            first = next((i for i, p in enumerate(ranked, 1) if p in want), None)
            hits += first is not None
            rr += 1 / first if first else 0
            if first is None:
                misses.append(q["id"])
        report[mode] = {"questions": len(qs), f"recall@{k}": round(hits / len(qs), 3),
                        "mrr": round(rr / len(qs), 3), "misses": misses}
    return report


# ---------------------------------------------------------------- full pipeline
NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in NUM.findall(text)]


def has_number(text: str, expected: float) -> bool:
    found = numbers_in(text)
    tol = max(0.06, abs(expected) * 0.01)
    if any(abs(f - expected) <= tol for f in found):
        return True
    return 0 < abs(expected) < 1 and any(abs(f - expected * 100) <= 0.6 for f in found)  # 0.2 written as 20%


def has_fact(text: str, fact) -> bool:
    options = fact if isinstance(fact, list) else [fact]
    low = text.lower()
    return any(o.lower() in low for o in options)


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return answer.strip() == REFUSAL or "don't have enough information" in a or "do not have enough information" in a


def score(q: dict, result: dict) -> dict:
    answer = result.get("answer") or ""
    refused = is_refusal(answer)
    row: dict = {"id": q["id"], "type": q["type"], "refused": refused}
    if q.get("route") is not None:
        r = result.get("route") or {}
        row["route_ok"] = (bool(r.get("needs_docs")) == ("docs" in q["route"])
                           and bool(r.get("needs_data")) == ("data" in q["route"]))
    if q.get("refuse"):
        row["correct"] = refused
        return row
    facts_ok = all(has_fact(answer, f) for f in q.get("facts") or [])
    nums_ok = all(has_number(answer, float(n)) for n in q.get("numbers") or [])
    row.update(facts_ok=facts_ok, numbers_ok=nums_ok, correct=facts_ok and nums_ok and not refused)
    if q.get("pages"):
        cited = {(c["doc"], c["page"]) for c in result.get("citations") or [] if c.get("type") == "sop"}
        row["cited_right_page"] = bool(cited & _pages(q))
    return row


def run_eval(copilot, run_id: str | None = None, limit: int | None = None, log=print) -> Path:
    """Run every question through the agents. Results are appended one by one, so an interrupted run
    (e.g. the free-tier daily limit) continues with `smartops eval --resume <run_id>`."""
    run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    qs = load_questions()[:limit] if limit else load_questions()
    for q in qs:
        if q["id"] in done:
            continue
        t = time.time()
        calls_before = getattr(copilot.llm, "calls", 0)
        try:
            result = copilot.ask(q["question"])
        except Exception as e:  # noqa: BLE001 - stop cleanly, keep what is done
            log(f"stopped at {q['id']}: {e}")
            log(f"continue later with: smartops eval --resume {run_id}")
            break
        row = score(q, result) | {
            "question": q["question"], "answer": result["answer"], "route": result["route"],
            "citations": result["citations"], "invalid_markers": result["invalid_markers"],
            "tool_calls": result["tool_calls"] or [], "llm_calls": getattr(copilot.llm, "calls", 0) - calls_before,
            "seconds": round(time.time() - t, 2)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log(f"{q['id']}: {'ok' if row['correct'] else 'WRONG'}")
    write_report(out)
    return out


def summarize(rows: list[dict]) -> dict:
    def rate(rs, key):
        rs = [r for r in rs if key in r]
        return (round(sum(bool(r[key]) for r in rs) / len(rs), 3), len(rs)) if rs else (None, 0)

    by_type = {}
    for t in ("docs", "data", "both", "none"):
        rs = [r for r in rows if r["type"] == t]
        by_type[t] = rate(rs, "correct")
    tool_rows = [r for r in rows if r["tool_calls"]]
    return {
        "questions": len(rows),
        "correct": rate(rows, "correct"),
        "correct_by_type": by_type,
        "route_accuracy": rate(rows, "route_ok"),
        "cited_right_page": rate(rows, "cited_right_page"),
        "wrong_refusals": rate([r for r in rows if r["type"] != "none"], "refused"),
        "invalid_citation_markers": sum(len(r["invalid_markers"]) for r in rows),
        "failed_tool_calls": sum(1 for r in rows for c in r["tool_calls"] if not c["ok"]),
        "avg_tool_calls_when_used": round(sum(len(r["tool_calls"]) for r in tool_rows) / len(tool_rows), 2)
        if tool_rows else None,
        "avg_llm_calls": round(sum(r["llm_calls"] for r in rows) / len(rows), 2) if rows else None,
    }


def write_report(out: Path) -> dict:
    path = out / "results.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")

    def fmt(v):
        return "-" if v[0] is None else f"{v[0] * 100:.0f}% ({round(v[0] * v[1])}/{v[1]})"

    lines = [f"# SmartOps evaluation - {out.name}", "", f"Questions answered: {s['questions']}", "",
             "| Metric | Value |", "|---|---|",
             f"| Correct answers (all) | {fmt(s['correct'])} |"]
    for t, v in s["correct_by_type"].items():
        lines.append(f"| Correct: {t} questions | {fmt(v)} |")
    lines += [f"| Router chose the right agents | {fmt(s['route_accuracy'])} |",
              f"| Cited the right SOP page | {fmt(s['cited_right_page'])} |",
              f"| Wrongly refused an answerable question | {fmt(s['wrong_refusals'])} |",
              f"| Invalid citation markers | {s['invalid_citation_markers']} |",
              f"| Failed tool calls | {s['failed_tool_calls']} |",
              f"| Avg tool calls (when the data agent ran) | {s['avg_tool_calls_when_used']} |",
              f"| Avg LLM calls per question | {s['avg_llm_calls']} |", "", "## Wrong answers", ""]
    for r in rows:
        if not r["correct"]:
            lines.append(f"- **{r['id']}** {r['question']}  \n  {r['answer'][:300]}")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return s
