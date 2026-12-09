"""LLM clients. Groq (OpenAI-compatible API, free tier) for real runs; a rule-based mock for tests.

Both expose one method: chat(messages, tools=None, json_mode=False) -> dict with keys
"content" (str | None) and "tool_calls" (list of {"id", "name", "arguments"}).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from .config import Settings


class LLMError(RuntimeError):
    pass


class GroqLLM:
    def __init__(self, settings: Settings):
        from openai import OpenAI

        key = os.environ.get(settings.api_key_env)
        if not key:
            raise LLMError(f"{settings.api_key_env} is not set. Put it in .env, or use SMARTOPS_LLM=mock.")
        self.client = OpenAI(api_key=key, base_url=settings.base_url, max_retries=0)
        self.model = settings.model
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> dict:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # noqa: BLE001
                status = getattr(e, "status_code", None)
                text = str(e)
                if status == 429 and ("per day" in text or "TPD" in text or "RPD" in text):
                    raise LLMError(f"daily limit reached for {self.model}: {text[:300]}") from e
                if status == 429 and attempt < 4:  # per-minute limit: wait and retry
                    time.sleep(min(60, 5 * 2 ** attempt))
                    continue
                if status == 400 and ("tool_use_failed" in text or "tool call validation" in text) and attempt < 2:
                    kwargs["temperature"] = 0.4  # malformed tool call: ask again, not identically
                    continue
                raise LLMError(f"LLM call failed ({status}): {text[:300]}") from e
        self.calls += 1
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        return {"content": strip_thinking(msg.content), "tool_calls": calls}


def strip_thinking(text: str | None) -> str | None:
    """Some open models prefix answers with <think>...</think>; drop it."""
    if text is None:
        return None
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class MockLLM:
    """Deterministic stand-in used by the tests (no network). Recognises which agent is calling it
    from the system prompt and returns plausible, rule-based output."""

    def __init__(self, settings: Settings | None = None):
        self.calls = 0

    def chat(self, messages: list[dict], tools: list[dict] | None = None, json_mode: bool = False) -> dict:
        self.calls += 1
        system = messages[0]["content"]
        question = _last_user_question(messages)
        q = question.lower()
        if "ROUTER" in system:
            data = any(w in q for w in ("how many", "count", "which incidents", "average", "rate", "per month",
                                         "breach", "most", "list incidents", "deployments did", "rolled back"))
            docs = any(w in q for w in ("sop", "policy", "target", "allowed", "must", "how long", "within",
                                         "rule", "procedure", "breach", "rpo", "rto", "window", "who can"))
            return {"content": json.dumps({"needs_docs": docs, "needs_data": data,
                                           "reason": "mock router"}), "tool_calls": []}
        if "SEARCH PLANNER" in system:
            return {"content": json.dumps({"queries": [question]}), "tool_calls": []}
        if "DATA ANALYST" in system:
            if not any(m.get("role") == "tool" for m in messages):
                table = "deployments" if "deploy" in q else "incidents"
                args: dict[str, Any] = {"table": table, "aggregations": [{"column": "*", "func": "count"}]}
                if "sev1" in q:
                    args["filters"] = [{"column": "severity", "op": "==", "value": "SEV1"}]
                return {"content": None, "tool_calls": [{"id": "call_1", "name": "query_table", "arguments": args}]}
            last = [m for m in messages if m.get("role") == "tool"][-1]["content"]
            return {"content": f"Result from the data: {last}", "tool_calls": []}
        if "ANSWER WRITER" in system:
            ctx = messages[-1]["content"]
            if "[S1]" not in ctx and "[D1]" not in ctx:
                return {"content": "I don't have enough information in the SOPs or the data to answer that.",
                        "tool_calls": []}
            marker = "[S1]" if "[S1]" in ctx else "[D1]"
            return {"content": f"Based on the evidence {marker}, here is the answer.", "tool_calls": []}
        return {"content": "", "tool_calls": []}


def _last_user_question(messages: list[dict]) -> str:
    for m in messages:
        if m.get("role") == "user":
            text = m["content"]
            match = re.search(r"QUESTION:\s*(.+)", text)
            return (match.group(1) if match else text).strip().splitlines()[0]
    return ""


def make_llm(settings: Settings):
    if settings.llm_provider == "mock":
        return MockLLM(settings)
    return GroqLLM(settings)
