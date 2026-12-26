"""Offline tests of the real production nodes, evidence helpers, and routing.

Run this named suite in a fresh process, separately from test_frontend.
Configuration/search modules are mocked before loading production source, so
neither .env nor a live provider client is loaded. No checkpointer is needed.
"""

from contextlib import ExitStack
import importlib.util
from pathlib import Path
import socket
import sys
import types
import unittest
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from evidence import validate_citations, validate_evidence, validated_source


ROOT = Path(__file__).resolve().parents[1]
CONTENT = "The sample instrument has three sensors. Its technical manual describes each sensor."
QUOTE = "The sample instrument has three sensors."
URL = "https://example.org/manual?edition=1#sensors"
SECOND_URL = "https://example.org/reference"


def evidence_item(url=URL, content=CONTENT):
    """Fresh controlled evidence: changing a test record cannot affect another."""
    return {"title": "Sample technical manual", "url": url, "content": content, "tool": "Tavily"}


def load_production_backend():
    """Load real source under private test aliases, with only service imports fake.

    Private aliases avoid reusing an agent.nodes module installed by another
    suite. Scoped module patches restore any existing entries when loading ends.
    The graph receives the actual functions compiled from agent/nodes.py.
    """
    config = types.ModuleType("config")
    config.llm = Mock(name="offline_gemini")
    web = types.ModuleType("tools.web_search")
    web.web_search = Mock(name="offline_tavily")
    wikipedia = types.ModuleType("tools.wikipedia_search")
    wikipedia.wikipedia_search = Mock(name="offline_wikipedia")

    node_spec = importlib.util.spec_from_file_location("_verdict_test_nodes", ROOT / "agent/nodes.py")
    nodes = importlib.util.module_from_spec(node_spec)
    graph_spec = importlib.util.spec_from_file_location("_verdict_test_graph", ROOT / "agent/graph.py")
    graph = importlib.util.module_from_spec(graph_spec)

    with patch.dict(sys.modules, {
        "config": config,
        "tools.web_search": web,
        "tools.wikipedia_search": wikipedia,
        "_verdict_test_nodes": nodes,
        "_verdict_test_graph": graph,
    }):
        node_spec.loader.exec_module(nodes)
        # This is the real nodes module, not replacement node implementations.
        with patch.dict(sys.modules, {"agent.nodes": nodes}):
            graph_spec.loader.exec_module(graph)
    return nodes, graph


class EvidenceTests(unittest.TestCase):
    def test_original_valid_url_is_preserved(self):
        self.assertEqual(validated_source(URL), {"url": URL, "domain": "example.org"})
        self.assertEqual(validate_evidence([evidence_item()])[0]["url"], URL)

    def test_invalid_url_shapes_are_rejected(self):
        for url in (None, "", "relative/path", "javascript:alert(1)", "https://",
                    "https://example.org:99999", "https://[broken", "https://user:password@example.org",
                    "https://example.org\\@other.org", "https://exa mple.org", "https://example..org"):
            with self.subTest(url=url):
                self.assertEqual(validate_evidence([evidence_item(url=url)]), [])

    def test_malformed_records_and_empty_content_are_rejected(self):
        records = [None, "not a record", {}, {"url": URL}, evidence_item(content=""),
                   evidence_item(content=" \n\t "), evidence_item(content=None), evidence_item(content=42)]
        self.assertEqual(validate_evidence(records), [])
        self.assertEqual(validate_evidence(None), [])
        self.assertEqual(validate_evidence({"url": URL}), [])

    def test_duplicate_urls_keep_first_without_mutating_input(self):
        first = evidence_item()
        duplicate = evidence_item(content="A different excerpt from the same exact URL.")
        result = validate_evidence([first, duplicate])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["content"], CONTENT)
        result[0]["title"] = "Changed only in result"
        self.assertEqual(first["title"], "Sample technical manual")

    def test_excerpt_limit_and_missing_title_are_preserved(self):
        item = evidence_item(content="a" * 1600)
        item["title"] = None
        cleaned = validate_evidence([item])
        self.assertEqual(len(cleaned[0]["content"]), 1500)
        self.assertEqual(cleaned[0]["title"], "Untitled")
        self.assertEqual(validate_evidence([evidence_item(content=" " * 1500 + "text")]), [])

    def test_citation_ids_must_be_real_in_range_integers(self):
        for source_id in (True, "1", 1.0, 0, -1, 9):
            with self.subTest(source_id=source_id):
                sources, valid = validate_citations(
                    [source_id], [{"source_id": source_id, "quote": QUOTE}], [evidence_item()]
                )
                self.assertEqual(sources, [])
                self.assertFalse(valid)

    def test_missing_mismatched_and_unselected_excerpts_are_rejected(self):
        for excerpts in ([], [{"source_id": 1, "quote": ""}],
                         [{"source_id": 1, "quote": "   "}],
                         [{"source_id": 1, "quote": "The instrument has ninety sensors."}],
                         [{"source_id": 2, "quote": QUOTE}], [None]):
            with self.subTest(excerpts=excerpts):
                _, valid = validate_citations([1], excerpts, [evidence_item()])
                self.assertFalse(valid)

    def test_quote_matching_normalizes_whitespace_but_not_words_or_case(self):
        item = evidence_item(content="The sample instrument\nhas three sensors.")
        self.assertEqual(validate_citations([1], [{"source_id": 1, "quote": QUOTE}], [item]), ([URL], True))
        for quote in (QUOTE.lower(), "The sample instrument has four sensors."):
            with self.subTest(quote=quote):
                self.assertFalse(validate_citations([1], [{"source_id": 1, "quote": quote}], [item])[1])

    def test_duplicate_selected_ids_are_deduplicated_and_order_is_preserved(self):
        evidence = [evidence_item(), evidence_item(url=SECOND_URL)]
        sources, valid = validate_citations(
            [2, 1, 2], [{"source_id": 1, "quote": QUOTE}, {"source_id": 2, "quote": QUOTE}], evidence
        )
        self.assertTrue(valid)
        self.assertEqual(sources, [SECOND_URL, URL])


    def test_diagnostics_distinguish_missing_invalid_and_mismatched_citations(self):
        cases = [
            ([1], [], "source_without_verified_excerpt(source_id=1)"),
            ([2], [], "invalid_source_id(position=1)"),
            ([1], [{"source_id": 1, "quote": "Changed wording."}],
             "quote_not_in_supplied_content(source_id=1)"),
            ([1], [{"source_id": 1, "quote": "  "}], "empty_quote(source_id=1)"),
            ([1], [{"source_id": 2, "quote": QUOTE}],
             "invalid_excerpt_fields_or_unselected_id(position=1)"),
        ]
        for ids, excerpts, expected in cases:
            with self.subTest(reason=expected):
                reasons = []
                result = validate_citations(ids, excerpts, [evidence_item()], diagnostics=reasons)
                self.assertEqual(result, validate_citations(ids, excerpts, [evidence_item()]))
                self.assertFalse(result[1])
                self.assertIn(expected, reasons)
                self.assertNotIn(QUOTE, " ".join(reasons))
                self.assertNotIn(URL, " ".join(reasons))

    def test_quotes_beyond_supplied_excerpt_are_rejected_with_safe_reason(self):
        evidence = validate_evidence([evidence_item(content="x" * 1500 + QUOTE)])
        reasons = []
        sources, valid = validate_citations(
            [1], [{"source_id": 1, "quote": QUOTE}], evidence, diagnostics=reasons
        )
        self.assertEqual(sources, [])
        self.assertFalse(valid)
        self.assertIn("quote_not_in_supplied_content(source_id=1)", reasons)


class BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Any accidental network use during module loading is a test failure.
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Offline tests forbid network access")):
            cls.nodes, cls.graph = load_production_backend()

    def setUp(self):
        self.patches = ExitStack()
        self.addCleanup(self.patches.close)
        self.patches.enter_context(patch.object(
            socket.socket, "connect", side_effect=AssertionError("Offline tests forbid network access")
        ))
        self.analyzer = self.patches.enter_context(patch.object(self.nodes, "analyzer_llm"))
        self.evaluator = self.patches.enter_context(patch.object(self.nodes, "evaluator_llm"))
        self.llm = self.patches.enter_context(patch.object(self.nodes, "llm"))
        self.tavily = self.patches.enter_context(patch.object(self.nodes, "web_search", return_value=[]))
        self.wikipedia = self.patches.enter_context(patch.object(self.nodes, "wikipedia_search", return_value=[]))
        self.analyzer.invoke.return_value = self.nodes.AnalysisResult(
            needs_research=True, search_query="sample instrument sensors", is_prediction=False
        )

    def state(self, **changes):
        state = {
            "messages": [HumanMessage(content="Does the sample instrument have three sensors?")],
            "claim": "The sample instrument has three sensors.",
            "needs_research": True,
            "search_query": "sample instrument sensors",
            "is_prediction": False,
            "evidence": [evidence_item()],
            "verdict": "",
            "explanation": "",
            "sources": [],
            "retry_count": 0,
            "error": "",
        }
        state.update(changes)
        return state

    def evaluation(self, **changes):
        response = {
            "verdict": "TRUE",
            "explanation": "The supplied technical manual states that the sample instrument has three sensors.",
            "source_ids": [1],
            "supporting_excerpts": [{"source_id": 1, "quote": QUOTE}],
        }
        response.update(changes)
        return self.nodes.EvaluationResult(**response)

    def assertInsufficient(self, result):
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")
        self.assertEqual(result["sources"], [])

    def test_analyzer_resets_previous_turn_evidence(self):
        previous = self.state(evidence=[evidence_item()], sources=[URL], verdict="TRUE", explanation="Old result")
        result = self.nodes.analyzer_node(previous)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["verdict"], "")
        self.assertEqual(result["explanation"], "")
        self.assertEqual(previous["evidence"], [evidence_item()])

    def test_analyzer_resets_retry_count_for_new_question(self):
        result = self.nodes.analyzer_node(self.state(retry_count=1, error="Previous failure"))
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(result["error"], "")

    def test_investigator_preserves_retry_evidence(self):
        self.wikipedia.return_value = [evidence_item(url=SECOND_URL)]
        result = self.nodes.investigator_node(self.state(retry_count=1))
        self.assertEqual([item["url"] for item in result["evidence"]], [URL, SECOND_URL])

    def test_investigator_removes_duplicates_within_and_between_tools(self):
        self.tavily.return_value = [evidence_item(), evidence_item()]
        self.wikipedia.return_value = [evidence_item(), evidence_item(url=SECOND_URL)]
        result = self.nodes.investigator_node(self.state(evidence=[]))
        self.assertEqual([item["url"] for item in result["evidence"]], [URL, SECOND_URL])

    def test_investigator_rejects_invalid_urls(self):
        self.tavily.return_value = [evidence_item(url="javascript:alert(1)"), evidence_item(url="broken")]
        self.wikipedia.return_value = [evidence_item()]
        result = self.nodes.investigator_node(self.state(evidence=[]))
        self.assertEqual([item["url"] for item in result["evidence"]], [URL])
        self.assertIn("Tavily returned no usable results", result["error"])

    def test_investigator_rejects_empty_content_and_malformed_records(self):
        self.tavily.return_value = [None, {}, evidence_item(content="  "), evidence_item()]
        result = self.nodes.investigator_node(self.state(evidence=[]))
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["evidence"][0]["content"], CONTENT)

    def test_tavily_failure_allows_wikipedia_to_continue(self):
        self.tavily.side_effect = RuntimeError("Offline Tavily failure")
        self.wikipedia.return_value = [evidence_item()]
        result = self.nodes.investigator_node(self.state(evidence=[]))
        self.wikipedia.assert_called_once_with("sample instrument sensors")
        self.assertEqual(result["evidence"][0]["tool"], "Wikipedia")
        self.assertIn("Tavily failed: RuntimeError", result["error"])

    def test_wikipedia_failure_preserves_tavily_evidence(self):
        self.tavily.return_value = [evidence_item()]
        self.wikipedia.side_effect = RuntimeError("Offline Wikipedia failure")
        result = self.nodes.investigator_node(self.state(evidence=[]))
        self.assertEqual(result["evidence"][0]["url"], URL)
        self.assertEqual(result["evidence"][0]["tool"], "Tavily")
        self.assertIn("Wikipedia failed: RuntimeError", result["error"])

    def test_empty_evidence_returns_insufficient_without_model_call(self):
        self.assertInsufficient(self.nodes.evaluator_node(self.state(evidence=[])))
        self.evaluator.invoke.assert_not_called()

    def test_unusable_evidence_is_removed_before_evaluation(self):
        self.assertInsufficient(self.nodes.evaluator_node(self.state(evidence=[evidence_item(url="bad")])))
        self.evaluator.invoke.assert_not_called()

    def test_invalid_source_ids_cannot_create_citations(self):
        self.evaluator.invoke.return_value = self.evaluation(
            source_ids=[99], supporting_excerpts=[{"source_id": 99, "quote": QUOTE}]
        )
        self.assertInsufficient(self.nodes.evaluator_node(self.state()))

    def test_mixed_valid_and_invalid_ids_reject_the_assessment(self):
        self.evaluator.invoke.return_value = self.evaluation(
            source_ids=[1, 99], supporting_excerpts=[{"source_id": 1, "quote": QUOTE}]
        )
        result = self.nodes.evaluator_node(self.state())
        self.assertInsufficient(result)
        self.assertNotEqual(result["explanation"], self.evaluator.invoke.return_value.explanation)

    def test_valid_support_preserves_all_supported_result_types(self):
        for verdict in ("TRUE", "FALSE", "MISLEADING", "RESEARCH SUMMARY"):
            with self.subTest(verdict=verdict):
                response = self.evaluation(verdict=verdict)
                self.evaluator.invoke.return_value = response
                result = self.nodes.evaluator_node(self.state())
                self.assertEqual(result, {"verdict": verdict, "explanation": response.explanation, "sources": [URL]})
        # Controlled verdicts test plumbing, not the truth of these synthetic examples.

    def test_duplicate_selected_ids_do_not_duplicate_sources(self):
        self.evaluator.invoke.return_value = self.evaluation(source_ids=[1, 1])
        self.assertEqual(self.nodes.evaluator_node(self.state())["sources"], [URL])

    def test_missing_supporting_excerpt_returns_insufficient(self):
        self.evaluator.invoke.return_value = self.evaluation(supporting_excerpts=[])
        self.assertInsufficient(self.nodes.evaluator_node(self.state()))

    def test_rejection_logs_identify_empty_explanation_without_exposing_content(self):
        self.evaluator.invoke.return_value = self.evaluation(explanation=" \n ")
        with patch("builtins.print") as output:
            self.assertInsufficient(self.nodes.evaluator_node(self.state()))
        logged = " ".join(str(call.args[0]) for call in output.call_args_list)
        self.assertIn("empty_explanation", logged)
        self.assertNotIn(QUOTE, logged)
        self.assertNotIn(URL, logged)

    def test_rejection_logs_identify_quote_mismatch_without_exposing_content(self):
        self.evaluator.invoke.return_value = self.evaluation(
            supporting_excerpts=[{"source_id": 1, "quote": "Altered private quote."}]
        )
        with patch("builtins.print") as output:
            self.assertInsufficient(self.nodes.evaluator_node(self.state()))
        logged = " ".join(str(call.args[0]) for call in output.call_args_list)
        self.assertIn("quote_not_in_supplied_content(source_id=1)", logged)
        self.assertIn("missing_sources_for_verdict", logged)
        self.assertNotIn("Altered private quote.", logged)

    def test_invented_or_altered_quote_returns_insufficient(self):
        self.evaluator.invoke.return_value = self.evaluation(
            supporting_excerpts=[{"source_id": 1, "quote": "The sample instrument has ninety sensors."}]
        )
        self.assertInsufficient(self.nodes.evaluator_node(self.state()))

    def test_whitespace_only_quote_formatting_difference_is_accepted(self):
        self.evaluator.invoke.return_value = self.evaluation()
        result = self.nodes.evaluator_node(self.state(evidence=[evidence_item(content="The sample instrument\nhas three sensors.")]))
        self.assertEqual(result["verdict"], "TRUE")
        self.assertEqual(result["sources"], [URL])

    def test_quote_must_match_the_selected_document(self):
        self.evaluator.invoke.return_value = self.evaluation()
        records = [evidence_item(content="This document describes only the casing."), evidence_item(url=SECOND_URL)]
        self.assertInsufficient(self.nodes.evaluator_node(self.state(evidence=records)))

    def test_future_prediction_guard_overrides_controlled_definitive_result(self):
        self.evaluator.invoke.return_value = self.evaluation()
        result = self.nodes.evaluator_node(self.state(is_prediction=True))
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")
        self.assertIn("uncertain future event", result["explanation"])
        self.assertEqual(result["sources"], [URL])

    def test_insufficient_evidence_can_have_no_citations(self):
        self.evaluator.invoke.return_value = self.evaluation(
            verdict="INSUFFICIENT EVIDENCE", explanation="The retrieved text does not establish the claim.",
            source_ids=[], supporting_excerpts=[]
        )
        result = self.nodes.evaluator_node(self.state())
        self.assertInsufficient(result)
        self.assertEqual(result["explanation"], self.evaluator.invoke.return_value.explanation)

    def test_evaluator_exception_returns_safe_fallback(self):
        self.evaluator.invoke.side_effect = RuntimeError("Offline model failure")
        result = self.nodes.evaluator_node(self.state())
        self.assertInsufficient(result)
        self.assertEqual(result["error"], "Evidence evaluation failed.")
        self.assertNotIn("Offline model failure", result["explanation"])

    def test_evaluator_failure_routes_to_responder_without_research_retry(self):
        self.evaluator.invoke.side_effect = RuntimeError("Offline model failure")
        self.tavily.return_value = [evidence_item()]
        result = self.graph.build_graph().invoke({"messages": [HumanMessage(content="Check the instrument.")]})
        self.assertEqual(result["error"], "Evidence evaluation failed.")
        self.assertEqual(result["retry_count"], 0)
        self.tavily.assert_called_once()
        self.wikipedia.assert_called_once()
        self.evaluator.invoke.assert_called_once()
        self.assertIsInstance(result["messages"][-1], AIMessage)

    def test_insufficient_evidence_triggers_at_most_one_retry(self):
        self.tavily.return_value = [evidence_item()]
        self.evaluator.invoke.return_value = self.evaluation(verdict="INSUFFICIENT EVIDENCE")
        result = self.graph.build_graph().invoke({"messages": [HumanMessage(content="Check the instrument.")]})
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")
        self.assertEqual(self.tavily.call_count, 2)
        self.assertEqual(self.wikipedia.call_count, 2)
        self.assertEqual(self.evaluator.invoke.call_count, 2)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(self.graph.route_after_evaluation(result), "responder")

    def test_simple_conversation_takes_the_direct_response_route(self):
        self.analyzer.invoke.return_value = self.nodes.AnalysisResult(
            needs_research=False, search_query="", is_prediction=False
        )
        self.llm.invoke.return_value = types.SimpleNamespace(text="Hello from the controlled response.")
        result = self.graph.build_graph().invoke({"messages": [HumanMessage(content="hello")]})
        self.assertEqual(result["messages"][-1].content, "Hello from the controlled response.")
        self.assertEqual(self.graph.route_after_analysis(result), "responder")
        self.tavily.assert_not_called()
        self.wikipedia.assert_not_called()
        self.evaluator.invoke.assert_not_called()

    def test_prediction_does_not_retry_research(self):
        self.analyzer.invoke.return_value = self.nodes.AnalysisResult(
            needs_research=True, search_query="instrument future design", is_prediction=True
        )
        self.tavily.return_value = [evidence_item()]
        self.evaluator.invoke.return_value = self.evaluation()
        result = self.graph.build_graph().invoke({"messages": [HumanMessage(content="Predict a future design.")]})
        self.assertEqual(result["verdict"], "INSUFFICIENT EVIDENCE")
        self.assertEqual(result["retry_count"], 0)
        self.tavily.assert_called_once()
        self.evaluator.invoke.assert_called_once()

    def test_source_ids_refer_to_the_cleaned_evidence_array(self):
        self.evaluator.invoke.return_value = self.evaluation()
        result = self.nodes.evaluator_node(self.state(evidence=[evidence_item(url="bad"), evidence_item()]))
        self.assertEqual(result["sources"], [URL])
        sent_data = self.evaluator.invoke.call_args.args[0][1].content
        self.assertNotIn('"url": "bad"', sent_data)

    def test_research_responder_preserves_frontend_metadata_without_model_call(self):
        result = self.nodes.responder_node(self.state(verdict="TRUE", explanation="Controlled explanation.", sources=[URL]))
        answer = result["messages"][-1]
        self.assertEqual(answer.additional_kwargs["investigation"], {
            "verdict": "TRUE", "explanation": "Controlled explanation.",
            "sources": [URL], "evidence_count": 1, "error": ""
        })
        self.assertIn(URL, answer.content)
        self.llm.invoke.assert_not_called()

    def test_schema_rejects_noninteger_source_ids_and_empty_quotes(self):
        for changes in ({"source_ids": [True]}, {"source_ids": ["1"]},
                        {"supporting_excerpts": [{"source_id": 1, "quote": ""}]}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValidationError):
                    self.evaluation(**changes)


if __name__ == "__main__":
    unittest.main()
