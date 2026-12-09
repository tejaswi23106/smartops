import json

from fastapi.testclient import TestClient

from smartops.api import create_app
from smartops.evaluation import RUNS, retrieval_eval, run_eval
from smartops.graph import Copilot
from smartops.llm import MockLLM


def make(settings, retriever):
    return Copilot(settings, llm=MockLLM(), retriever=retriever)


def test_docs_and_data_question_runs_all_four_agents(settings, retriever):
    r = make(settings, retriever).ask("How many SEV1 incidents breached the SOP acknowledgement target?")
    assert [t["agent"] for t in r["trace"]] == ["router", "sop_agent", "data_agent", "answer_agent"]
    assert r["tool_calls"] and all(c["ok"] for c in r["tool_calls"])
    assert r["findings"][0]["result"]["rows"] == [{"count": 8}]  # the mock asks for all SEV1 incidents
    assert r["citations"] and not r["invalid_markers"]


def test_docs_only_question_skips_the_data_agent(settings, retriever):
    r = make(settings, retriever).ask("What is the RPO for Tier 1 services?")
    assert [t["agent"] for t in r["trace"]] == ["router", "sop_agent", "answer_agent"]
    assert r["citations"][0]["type"] == "sop" and r["citations"][0]["file"].endswith(".pdf")


def test_out_of_scope_question_is_declined(settings, retriever):
    r = make(settings, retriever).ask("Who won the cricket world cup?")
    assert [t["agent"] for t in r["trace"]] == ["router", "answer_agent"]
    assert "don't have enough information" in r["answer"] and r["citations"] == []


def test_api(settings, retriever):
    client = TestClient(create_app(make(settings, retriever)))
    assert client.get("/api/health").json()["status"] == "ok"
    body = client.post("/api/ask", json={"question": "How many deployments were rolled back?"}).json()
    assert body["route"]["needs_data"] and body["findings"]
    assert "SmartOps" in client.get("/").text
    assert client.get("/sops/SOP-01_Incident_Response.pdf").status_code == 200
    assert client.post("/api/ask", json={"question": ""}).status_code == 422


def test_eval_runner_resumes(settings, retriever, tmp_path, monkeypatch):
    monkeypatch.setattr("smartops.evaluation.RUNS", tmp_path)
    out = run_eval(make(settings, retriever), run_id="t", limit=3, log=lambda *_: None)
    assert len((out / "results.jsonl").read_text().splitlines()) == 3
    run_eval(make(settings, retriever), run_id="t", limit=5, log=lambda *_: None)
    lines = (out / "results.jsonl").read_text().splitlines()
    assert [json.loads(l)["id"] for l in lines] == ["d01", "d02", "d03", "d04", "d05"]
    assert "Correct answers" in (out / "report.md").read_text()


def test_retrieval_eval_reports_all_modes(settings, retriever):
    rep = retrieval_eval(settings, retriever)
    assert set(rep) == {"vector", "bm25", "hybrid"}
    assert rep["bm25"]["questions"] == 26  # 18 document + 8 document-and-data questions


def test_data_agent_errors_are_unwrapped(settings, retriever):
    import pytest

    from smartops.llm import LLMError

    class Failing(MockLLM):
        def chat(self, messages, tools=None, json_mode=False):
            if "DATA ANALYST" in messages[0]["content"]:
                raise LLMError("daily limit reached for test-model")
            return super().chat(messages, tools, json_mode)

    with pytest.raises(LLMError, match="daily limit"):
        Copilot(settings, llm=Failing(), retriever=retriever).ask("How many deployments were rolled back?")
