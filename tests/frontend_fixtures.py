"""Offline test fixtures only. Production never imports this module.

Use the real graph/routing/checkpointer with deterministic node replacements.
Neither config.py nor .env is imported, and SQLite is redirected to a temp file.
"""

import importlib
from pathlib import Path
import sys
import types

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_stream_writer


ROOT = Path(__file__).resolve().parents[1]
REAL_SAVER = SqliteSaver.from_conn_string


def analyzer_node(state):
    question = state["messages"][-1].content
    if question == "test failure":
        raise RuntimeError("Offline test failure")
    return {
        "claim": question,
        "needs_research": question.lower() not in ("hello", "hi"),
        "search_query": question,
        "is_prediction": "2030" in question,
        "evidence": [],
        "verdict": "",
        "explanation": "",
        "sources": [],
        "retry_count": 0,
        "error": "",
    }


def investigator_node(state):
    writer = get_stream_writer()
    writer("Searching Tavily...")
    writer("Tavily returned 1 results")
    writer("Searching Wikipedia...")
    writer("Wikipedia returned 1 results")
    # An arbitrary custom event must not be rendered as a progress summary.
    writer("UNRECOGNIZED_CUSTOM_EVENT")
    return {
        "evidence": [
            {"title": "Offline reference", "url": "https://example.org/reference", "content": "Test evidence", "tool": "Tavily"},
            {"title": "Offline reference two", "url": "https://en.wikipedia.org/wiki/Example", "content": "Test extract", "tool": "Wikipedia"},
        ],
        "error": "",
    }


def evaluator_node(state):
    question = state["claim"]
    if "retry" in question and state["retry_count"] == 0:
        verdict = "INSUFFICIENT EVIDENCE"
    elif "2030" in question:
        verdict = "INSUFFICIENT EVIDENCE"
    elif "10%" in question:
        verdict = "FALSE"
    elif "manufacturing" in question:
        verdict = "RESEARCH SUMMARY"
    elif "misleading" in question:
        verdict = "MISLEADING"
    else:
        verdict = "TRUE"
    return {
        "verdict": verdict,
        "explanation": "Offline test explanation for: " + question,
        "sources": [item["url"] for item in state["evidence"]],
    }


def responder_node(state):
    metadata = {}
    content = "Hello! What would you like to investigate?"
    if state["needs_research"]:
        content = "VERDICT: " + state["verdict"]
        metadata = {
            "verdict": state["verdict"],
            "explanation": state["explanation"],
            "sources": state["sources"],
            "evidence_count": len(state["evidence"]),
            "error": state["error"],
        }
    return {"messages": [AIMessage(content=content, additional_kwargs={"investigation": metadata})]}


def install_isolated_backend(database):
    database = Path(database).resolve()
    if database == ROOT / "memory.db":
        raise ValueError("Tests must not use the application's conversation database")
    nodes = types.ModuleType("agent.nodes")
    for function in (analyzer_node, investigator_node, evaluator_node, responder_node):
        setattr(nodes, function.__name__, function)
    sys.modules["agent.nodes"] = nodes
    # The app still calls the real graph and SqliteSaver. Only this test process
    # redirects the connection, before app.py is executed.
    SqliteSaver.from_conn_string = staticmethod(lambda _connection: REAL_SAVER(str(database)))
    return importlib.import_module("agent.graph").build_graph


def seed_history(database, build_graph):
    with REAL_SAVER(str(database)) as memory:
        graph = build_graph(checkpointer=memory)
        graph.update_state(
            {"configurable": {"thread_id": "legacy_case"}},
            {"messages": [HumanMessage(content="An older saved investigation"), AIMessage(content="Legacy answer without metadata.")]},
            as_node="responder",
        )
        graph.update_state(
            {"configurable": {"thread_id": "long_case"}},
            {"messages": [HumanMessage(content="A very long investigation title " * 10), AIMessage(content="A previous conversational response.")]},
            as_node="responder",
        )
