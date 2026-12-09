"""Wire the four agents into a LangGraph state machine."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .agents import State, make_answer_agent, make_data_agent, make_router, make_sop_agent
from .config import Settings
from .docs import load_chunks
from .llm import make_llm
from .retrieval import Retriever


def build_graph(settings: Settings, llm=None, retriever: Retriever | None = None):
    llm = llm or make_llm(settings)
    retriever = retriever or Retriever(load_chunks(settings.sops_dir), settings)
    g = StateGraph(State)
    g.add_node("router", make_router(llm))
    g.add_node("sop_agent", make_sop_agent(llm, retriever))
    g.add_node("data_agent", make_data_agent(llm, settings))
    g.add_node("answer_agent", make_answer_agent(llm))

    def after_router(s: State) -> str:
        if s["route"]["needs_docs"]:
            return "sop_agent"
        return "data_agent" if s["route"]["needs_data"] else "answer_agent"

    def after_sop(s: State) -> str:
        return "data_agent" if s["route"]["needs_data"] else "answer_agent"

    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, ["sop_agent", "data_agent", "answer_agent"])
    g.add_conditional_edges("sop_agent", after_sop, ["data_agent", "answer_agent"])
    g.add_edge("data_agent", "answer_agent")
    g.add_edge("answer_agent", END)
    return g.compile(), llm, retriever


class Copilot:
    """Build once, ask many times (the embedding model and index are loaded at start-up)."""

    def __init__(self, settings: Settings | None = None, llm=None, retriever: Retriever | None = None):
        self.settings = settings or Settings()
        self.graph, self.llm, self.retriever = build_graph(self.settings, llm, retriever)

    def ask(self, question: str) -> dict:
        state = self.graph.invoke({"question": question.strip(), "trace": []})
        return {k: state.get(k) for k in ("question", "route", "answer", "citations", "sources", "findings",
                                          "tool_calls", "invalid_markers", "trace")}
