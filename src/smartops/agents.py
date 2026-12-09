"""The four agents. Each is a function from the shared graph state to a partial state update.

    router  ->  sop_agent (if documents needed)  ->  data_agent (if data needed)  ->  answer_agent

The SOP agent runs before the data agent on purpose: a question like "which SEV1 incidents breached
the acknowledgement target?" needs the target from the SOP before the data can be filtered.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, TypedDict

from .config import Settings
from .mcp_client import connect
from .retrieval import Retriever

REFUSAL = "I don't have enough information in the SOPs or the data to answer that."


class State(TypedDict, total=False):
    question: str
    route: dict
    queries: list[str]
    sources: list[dict]       # retrieved SOP passages, labelled S1..Sn
    findings: list[dict]      # successful tool results, labelled D1..Dn
    tool_calls: list[dict]    # every tool call, including failed ones
    data_summary: str
    answer: str
    citations: list[dict]
    invalid_markers: list[str]
    trace: list[dict]


def _step(state: State, agent: str, started: float, **info: Any) -> list[dict]:
    return [*state.get("trace", []), {"agent": agent, "ms": round((time.time() - started) * 1000), **info}]


def _json(text: str | None) -> dict:
    if not text:
        return {}
    match = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}


DOC_TOPICS = ("SOP-01 incident response (severity levels, acknowledgement and resolution targets, escalation, "
              "status updates, postmortems); SOP-02 change and deployment management (change types, approvals, "
              "deployment windows, change freeze, rollback criteria, change failure rate target); SOP-03 access "
              "management (access requests, production access, access reviews, offboarding, MFA); SOP-04 backup "
              "and disaster recovery (service tiers, RPO/RTO, backup schedule, retention, restore drills); "
              "SOP-05 on-call policy (rotation, eligibility, expectations, fatigue limits, compensation, alerts)")
DATA_TOPICS = ("incidents table (Jul-Nov 2026: severity, service, team, time to acknowledge, time to resolve, "
               "root cause, postmortem done) and deployments table (Jul-Nov 2026: service, team, weekday, "
               "standard/emergency, outcome success/failed/rolled_back, duration)")


def make_router(llm):
    system = (
        "You are the ROUTER of an operations copilot for Kestrel Cloud. Decide what evidence a question needs.\n"
        f"Documents: {DOC_TOPICS}.\nData: {DATA_TOPICS}.\n"
        "needs_docs: the answer depends on a policy, rule, target or procedure.\n"
        "needs_data: the answer needs counts, lists, averages or rates from the incident or deployment records.\n"
        "Both can be true (e.g. 'which incidents breached the SOP target?'). If the question is about anything "
        "else, set both to false.\n"
        'Reply with JSON only: {"needs_docs": true|false, "needs_data": true|false, "reason": "<short>"}')

    def router(state: State) -> State:
        t = time.time()
        out = _json(llm.chat([{"role": "system", "content": system},
                              {"role": "user", "content": f"QUESTION: {state['question']}"}],
                             json_mode=True)["content"])
        route = {"needs_docs": bool(out.get("needs_docs", True)), "needs_data": bool(out.get("needs_data", False)),
                 "reason": str(out.get("reason", ""))[:200]}
        return {"route": route, "trace": _step(state, "router", t, route=route)}

    return router


def make_sop_agent(llm, retriever: Retriever):
    system = ("You are the SEARCH PLANNER for a library of operations SOPs. Write 1 to 3 short search queries "
              "that would find the policy text needed to answer the question. Split questions that mention "
              "several topics. Use the SOPs' vocabulary (e.g. 'acknowledge', 'RPO', 'rollback').\n"
              'Reply with JSON only: {"queries": ["...", "..."]}')

    def sop_agent(state: State) -> State:
        t = time.time()
        out = _json(llm.chat([{"role": "system", "content": system},
                              {"role": "user", "content": f"QUESTION: {state['question']}"}],
                             json_mode=True)["content"])
        queries = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:3]
        queries = [state["question"], *queries]  # the original question is always searched too
        hits = retriever.search(queries)
        sources = [{"id": f"S{i}", "doc": h.chunk.doc, "title": h.chunk.title, "page": h.chunk.page,
                    "section": h.chunk.section, "text": h.chunk.text, "file": h.chunk.file}
                   for i, h in enumerate(hits, 1)]
        return {"queries": queries, "sources": sources,
                "trace": _step(state, "sop_agent", t, queries=queries,
                               retrieved=[f"{s['doc']} p.{s['page']}" for s in sources])}

    return sop_agent


def make_data_agent(llm, settings: Settings):
    def data_agent(state: State) -> State:
        t = time.time()
        try:
            findings, calls, summary, read_only = asyncio.run(_run_data_agent(llm, settings, state))
        except BaseExceptionGroup as eg:  # the MCP client's task group wraps errors; surface the real one
            raise _first_leaf(eg) from eg
        return {"findings": findings, "tool_calls": calls, "data_summary": summary,
                "trace": _step(state, "data_agent", t, tool_calls=len(calls), read_only_tools=read_only)}

    return data_agent


def _first_leaf(eg: BaseExceptionGroup) -> BaseException:
    e: BaseException = eg
    while isinstance(e, BaseExceptionGroup):
        e = e.exceptions[0]
    return e


async def _run_data_agent(llm, settings: Settings, state: State):
    async with connect(settings) as tools:
        schema = await tools.call("list_tables", {})
        policy = "\n".join(f"[{s['id']}] ({s['doc']}, p.{s['page']}) {s['text']}" for s in state.get("sources", []))
        system = (
            "You are the DATA ANALYST of an operations copilot. Answer the data part of the question by calling "
            "the read-only tools; never guess numbers. Call describe_table when you need a column's values. "
            "Use thresholds from the policy excerpts when the question refers to a target or rule. Prefer one "
            "aggregated query over fetching many rows. When you have the numbers, reply with a short summary "
            "of what you found and stop.\n"
            f"Tables: {json.dumps(schema)}\n" + (f"Policy excerpts:\n{policy}\n" if policy else ""))
        messages: list[dict] = [{"role": "system", "content": system},
                                {"role": "user", "content": f"QUESTION: {state['question']}"}]
        findings: list[dict] = []
        calls: list[dict] = []
        summary = ""
        for _ in range(settings.max_tool_calls):
            reply = llm.chat(messages, tools=tools.openai_tools())
            if not reply["tool_calls"]:
                summary = reply["content"] or ""
                break
            messages.append({"role": "assistant", "content": reply["content"] or "", "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                for c in reply["tool_calls"]]})
            for c in reply["tool_calls"]:
                result = await tools.call(c["name"], c["arguments"])
                ok = "error" not in result
                calls.append({"tool": c["name"], "arguments": c["arguments"], "ok": ok,
                              "error": result.get("error") if not ok else None})
                if ok and c["name"] == "query_table":
                    findings.append({"id": f"D{len(findings) + 1}", "tool": c["name"],
                                     "arguments": c["arguments"], "result": result})
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                 "content": json.dumps(result)[:6000]})
        else:
            summary = "Stopped after the maximum number of tool calls."
        return findings, calls, summary, tools.read_only()


def make_answer_agent(llm):
    system = (
        "You are the ANSWER WRITER of an operations copilot. Answer the question using ONLY the evidence given: "
        "SOP passages [S1], [S2]... and data results [D1], [D2]... Put the marker of the evidence after each "
        "claim, e.g. 'SEV1 pages must be acknowledged within 5 minutes [S1].' Take every number from the "
        "evidence; do not compute new statistics beyond simple arithmetic you show. Be concise: a direct answer "
        f"first, then the key details. If the evidence does not answer the question, reply exactly: {REFUSAL}")

    def answer_agent(state: State) -> State:
        t = time.time()
        sources, findings = state.get("sources", []), state.get("findings", [])
        parts = [f"[{s['id']}] ({s['doc']}, p.{s['page']}, {s['section']}) {s['text']}" for s in sources]
        parts += [f"[{d['id']}] query {json.dumps(d['arguments'])} -> {json.dumps(d['result']['rows'])} "
                  f"(matched_rows={d['result']['matched_rows']})" for d in findings]
        if state.get("data_summary"):
            parts.append(f"Analyst note (not citable): {state['data_summary']}")
        evidence = "\n".join(parts) if parts else "(no evidence found)"
        if not sources and not findings:
            answer = REFUSAL
        else:
            answer = llm.chat([{"role": "system", "content": system},
                               {"role": "user", "content": f"QUESTION: {state['question']}\n\nEVIDENCE:\n{evidence}"}]
                              )["content"] or REFUSAL
        known = {s["id"]: s for s in sources} | {d["id"]: d for d in findings}
        used = list(dict.fromkeys(re.findall(r"\[([SD]\d+)\]", answer)))
        citations = []
        for m in used:
            if m in known and m.startswith("S"):
                s = known[m]
                citations.append({"marker": m, "type": "sop", "doc": s["doc"], "title": s["title"],
                                  "page": s["page"], "section": s["section"], "file": s["file"]})
            elif m in known:
                citations.append({"marker": m, "type": "data", "table": known[m]["arguments"].get("table"),
                                  "query": known[m]["arguments"]})
        invalid = [m for m in used if m not in known]
        return {"answer": answer, "citations": citations, "invalid_markers": invalid,
                "trace": _step(state, "answer_agent", t, citations=len(citations), invalid_markers=invalid)}

    return answer_agent
