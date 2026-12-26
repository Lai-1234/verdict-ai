"""Run with: .venv/Scripts/python.exe -m unittest tests.test_frontend -v"""

from pathlib import Path
import tempfile
import unittest

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from frontend import SUGGESTIONS, VERDICT_STYLES, message_text, source_links, validated_source, widget_token
from tests.frontend_fixtures import ROOT, REAL_SAVER, install_isolated_backend, seed_history


class SourceTests(unittest.TestCase):
    def test_original_source_url_is_preserved(self):
        url = "https://www.example.org/article?q=one%20two&ref=3#section"
        self.assertEqual(validated_source(url), {"url": url, "domain": "example.org"})

    def test_invalid_and_unsafe_links_are_rejected(self):
        for url in (None, "", "javascript:alert(1)", "data:text/html,x", "//example.org",
                    "https://", "https://[broken", "https://example.org:99999",
                    "https://user:password@example.org", "https://example.org/\nfoo",
                    "https://example.org\\@evil.org", "https://exa mple.org",
                    "https://..", "https://-invalid.example", "https://example..org"):
            with self.subTest(url=url):
                self.assertIsNone(validated_source(url))

    def test_source_numbers_and_provided_titles_are_preserved(self):
        links = source_links(["bad", {"url": "https://example.org", "title": "Provided title"}])
        self.assertEqual(links[0]["number"], 2)
        self.assertEqual(links[0]["title"], "Provided title")
        self.assertNotIn("description", links[0])

    def test_source_titles_and_excerpts_come_from_matching_existing_evidence(self):
        url = "https://example.org/article"
        links = source_links([url, "https://other.example/article"], [
            {"url": url, "title": "Original article title", "content": "Original excerpt."}
        ])
        self.assertEqual(links[0]["title"], "Original article title")
        self.assertEqual(links[0]["description"], "Original excerpt.")
        self.assertEqual(links[0]["url"], url)
        self.assertNotIn("title", links[1])

    def test_only_public_message_text_is_used(self):
        message = AIMessage(content=[{"type": "reasoning", "text": "HIDDEN"}, {"type": "text", "text": "Public reply"}])
        self.assertEqual(message_text(message), "Public reply")


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="verdict-ui-test-")
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / "test.db"
        self.build_graph = install_isolated_backend(self.database)
        seed_history(self.database, self.build_graph)
        self.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        self.app.run()
        self.assertHealthy()

    def assertHealthy(self):
        self.assertFalse(self.app.exception, [error.value for error in self.app.exception])
        self.assertFalse(self.app.error, [error.value for error in self.app.error])
        self.assertNotIn("None", [item.value for item in self.app.markdown])
        keys = [item.key for item in self.app.button]
        self.assertEqual(len(keys), len(set(keys)))

    def submit(self, text):
        self.app.chat_input(key="investigation_input").set_value(text).run()
        self.assertHealthy()

    def test_new_session_is_blank_and_history_is_available(self):
        self.assertNotIn(self.app.session_state["thread_id"], ("legacy_case", "long_case"))
        self.assertEqual(len([item for item in self.app.button if item.key.startswith("suggestion_")]), 4)
        self.assertEqual(len([item for item in self.app.button if item.key.startswith("history_")]), 2)
        self.assertFalse(self.app.chat_message)

    def test_switch_to_legacy_history_and_create_new_case(self):
        self.app.button(key=f"history_{widget_token('legacy_case')}").click().run()
        self.assertHealthy()
        self.assertEqual(self.app.session_state["thread_id"], "legacy_case")
        self.assertIn("Legacy answer without metadata.", [item.value for item in self.app.markdown])
        self.app.button(key="new_investigation").click().run()
        self.assertHealthy()
        self.assertNotEqual(self.app.session_state["thread_id"], "legacy_case")
        self.assertEqual(len(self.app.chat_message), 0)

    def test_all_suggestions_submit_the_actual_question(self):
        for index, (_, _, question) in enumerate(SUGGESTIONS):
            with self.subTest(question=question):
                self.app.button(key="new_investigation").click().run()
                self.app.button(key=f"suggestion_{index}").click().run()
                self.assertHealthy()
                self.assertFalse(any(item.key.startswith("suggestion_") for item in self.app.button))
                with REAL_SAVER(str(self.database)) as memory:
                    graph = self.build_graph(checkpointer=memory)
                    state = graph.get_state({"configurable": {"thread_id": self.app.session_state["thread_id"]}})
                    self.assertEqual(state.values["messages"][0].content, question)
                    self.assertIsInstance(state.values["messages"][-1], AIMessage)
                    self.assertTrue(state.values["messages"][-1].additional_kwargs["investigation"])

    def test_greeting_uses_direct_route_without_tool_progress(self):
        self.submit("hello")
        self.assertIn("Hello! What would you like to investigate?", [item.value for item in self.app.markdown])
        labels = [item.label for item in self.app.status]
        self.assertFalse(any("Tavily" in label or "Wikipedia" in label for label in labels))
        self.assertEqual(self.app.status[0].state, "complete")
        self.assertFalse(self.app.status[0].proto.expanded)

    def test_real_graph_retries_and_streams_tools(self):
        self.submit("retry this research")
        labels = [item.label for item in self.app.status]
        self.assertIn("Research retried with a revised query", labels)
        self.assertEqual(labels.count("Tavily · 1 results returned"), 2)
        self.assertEqual(labels.count("Wikipedia · 1 results returned"), 2)
        self.assertNotIn("UNRECOGNIZED_CUSTOM_EVENT", [item.value for item in self.app.markdown])
        self.assertEqual(self.app.status[0].state, "complete")

    def test_answer_and_metadata_survive_rerun_and_followup(self):
        self.submit("verify this claim")
        expected = "Offline test explanation for: verify this claim"
        self.assertIn(expected, [item.value for item in self.app.markdown])
        self.app.run()
        self.assertHealthy()
        self.assertIn(expected, [item.value for item in self.app.markdown])
        self.submit("hello")
        self.assertIn(expected, [item.value for item in self.app.markdown])
        self.assertIn("Hello! What would you like to investigate?", [item.value for item in self.app.markdown])
        self.assertEqual(len(self.app.chat_message), 4)

    def test_stream_failure_has_error_state_without_none(self):
        self.app.chat_input(key="investigation_input").set_value("test failure").run()
        self.assertFalse(self.app.exception)
        self.assertTrue(self.app.error)
        self.assertEqual(self.app.status[0].state, "error")
        self.assertFalse(any(item.state == "running" for item in self.app.status))
        self.assertNotIn("None", [item.value for item in self.app.markdown])


class VerdictRenderingTests(unittest.TestCase):
    def render(self, metadata):
        # This small script calls only the frontend renderer, with isolated data.
        app = AppTest.from_string(
            "import streamlit as st\n"
            "from langchain_core.messages import AIMessage\n"
            "from frontend import display_ai_response\n"
            "display_ai_response(AIMessage(content='Plain fallback', "
            "additional_kwargs={'investigation': st.session_state['metadata']}), 'test')"
        )
        app.session_state["metadata"] = metadata
        app.run()
        self.assertFalse(app.exception, [item.value for item in app.exception])
        self.assertNotIn("None", [item.value for item in app.markdown])
        return app

    def test_all_five_verdicts_preserve_explanation_sources_and_warning(self):
        for verdict in VERDICT_STYLES:
            with self.subTest(verdict=verdict):
                app = self.render({"verdict": verdict, "explanation": "Evidence explanation.",
                                   "sources": ["https://example.org/reference"], "evidence_count": 3,
                                   "error": "Wikipedia returned no usable results."})
                self.assertIn("Evidence explanation.", [item.value for item in app.markdown])
                self.assertEqual(app.link_button[0].url, "https://example.org/reference")
                self.assertEqual(len(app.expander), 1)
                self.assertEqual(len(app.warning), 1)
                html = "".join(item.value for item in app.html)
                self.assertIn(verdict, html)
                self.assertIn("<strong>3</strong> evidence collected", html)

    def test_missing_metadata_and_none_fields_do_not_render_none(self):
        for metadata in (None, {}, {"verdict": "UNKNOWN"}):
            with self.subTest(metadata=metadata):
                app = self.render(metadata)
                self.assertEqual(app.markdown[0].value, "Plain fallback")
        app = self.render({"verdict": "TRUE", "explanation": None, "sources": None, "evidence_count": None, "error": None})
        self.assertIn("Not recorded", "".join(item.value for item in app.html))
        self.assertFalse(app.link_button)

    def test_generated_content_is_not_inserted_as_html(self):
        malicious = '<img src=x onerror="alert(1)">'
        app = self.render({"verdict": "TRUE", "explanation": malicious, "sources": ["javascript:alert(1)"]})
        self.assertFalse(app.link_button)
        self.assertTrue(all(malicious not in item.value for item in app.html))
        self.assertFalse(app.markdown[0].proto.allow_html)


if __name__ == "__main__":
    unittest.main()
