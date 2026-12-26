"""Reusable presentation helpers. No model calls or configuration secrets here."""

import hashlib
from html import escape
import re

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from evidence import validated_source


# Original shield and magnifying-glass mark; only trusted static SVG uses HTML.
LOGO = '''<svg viewBox="0 0 64 64" fill="none" aria-hidden="true">
<path d="M32 6 53 14v16c0 13-9 22-21 28C20 52 11 43 11 30V14L32 6Z"
stroke="currentColor" stroke-width="2.5" stroke-linejoin="round"/>
<circle cx="29" cy="28" r="9" stroke="currentColor" stroke-width="2.5"/>
<path d="m36 35 8 8M25 28l3 3 5-6" stroke="currentColor" stroke-width="2.5"
stroke-linecap="round" stroke-linejoin="round"/></svg>'''

VERDICT_STYLES = {
    "TRUE": ("true", "Claim supported by the available evidence", "check_circle"),
    "FALSE": ("false", "Claim contradicted by the available evidence", "cancel"),
    "MISLEADING": ("misleading", "Important context is missing", "warning"),
    "INSUFFICIENT EVIDENCE": (
        "insufficient", "A reliable conclusion cannot be established", "help"
    ),
    "RESEARCH SUMMARY": ("summary", "Research findings and analysis", "article"),
}

SUGGESTIONS = (
    ("COMMON CLAIMS", "psychology", "Do humans only use 10% of their brains?"),
    ("SCIENCE & NATURE", "bolt", "Is lightning hotter than the surface of the Sun?"),
    ("FUTURE PREDICTIONS", "code", "Will AI replace all software engineers by 2030?"),
    ("EXPLORE A TOPIC", "precision_manufacturing", "How is AI transforming the manufacturing industry?"),
)


def widget_token(*parts):
    """Stable CSS-safe keys, including for old or user-supplied thread IDs."""
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()[:20]


def message_text(message):
    """Render text blocks only; never expose model reasoning blocks or None."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n\n".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content
            if isinstance(part, str)
            or (isinstance(part, dict) and part.get("type") == "text"
                and isinstance(part.get("text"), str))
        )
    return ""


def plain_label(value):
    """Keep titles and domains literal inside Streamlit's Markdown labels."""
    return re.sub(r"([\\`*_{}\[\]<>()#+.!|~-])", r"\\\1", value)


def source_links(sources, evidence=None):
    """Keep citation numbering even if an invalid link must be skipped."""
    if not isinstance(sources, list):
        return []
    details = {
        item["url"]: item for item in (evidence or [])
        if isinstance(item, dict) and isinstance(item.get("url"), str)
    }
    links = []
    for number, source in enumerate(sources, 1):
        # Current metadata contains strings. Accept titles only when provided.
        url = source.get("url") if isinstance(source, dict) else source
        link = validated_source(url)
        if link:
            link["number"] = number
            provided = source if isinstance(source, dict) else details.get(url, {})
            title = provided.get("title")
            if isinstance(title, str) and title.strip() and title != "Untitled":
                link["title"] = title
            description = provided.get("description") or provided.get("content")
            if isinstance(description, str) and description.strip():
                excerpt = " ".join(description.split())
                link["description"] = excerpt[:180] + ("…" if len(excerpt) > 180 else "")
            links.append(link)
    return links


def get_investigation_history(graph, memory):
    """Read the existing checkpoint index; titles come from real user messages."""
    memory.setup()
    rows = memory.conn.execute("""
        SELECT thread_id FROM checkpoints
        WHERE checkpoint_ns = ''
        GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC
    """).fetchall()
    investigations = []
    for (thread_id,) in rows:
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
        messages = state.values.get("messages", [])
        first_question = next((item for item in messages if isinstance(item, HumanMessage)), None)
        if first_question is not None:
            title = " ".join(message_text(first_question).split()) or "Untitled investigation"
            investigations.append({"thread_id": thread_id, "title": title})
    return investigations


def display_brand():
    st.html(
        '<div class="brand"><span class="brand-mark">' + LOGO + '</span>'
        '<div><div class="brand-name">Verdict <span>AI</span></div>'
        '<p>Research. Verify. Discover.</p></div></div>'
    )


def display_workspace_header():
    """Reuse the same original SVG mark in the compact application header."""
    st.html(
        '<header class="workspace-header">'
        '<div class="header-brand"><span class="header-mark">' + LOGO + '</span>'
        '<div><span class="header-name">Verdict <span>AI</span></span>'
        '<p>Research. Verify. Discover.</p></div></div>'
        '<span class="workspace-label">RESEARCH WORKSPACE</span>'
        '</header>'
    )


def display_history(investigations, active_thread, on_select):
    with st.container(key="investigation_history", gap="xsmall"):
        st.html(
            '<div class="history-heading">INVESTIGATIONS'
            f'<span>{len(investigations)}</span></div>'
        )
        if not investigations:
            st.caption("Your first investigation starts with a question.")
        for investigation in investigations:
            thread_id = investigation["thread_id"]
            title = investigation["title"]
            active = thread_id == active_thread
            token = widget_token(thread_id)
            prefix = "history_active" if active else "history_item"
            with st.container(key=f"{prefix}_{token}"):
                st.button(
                    plain_label(title),
                    icon=":material/chat_bubble:" if active else ":material/chat_bubble_outline:",
                    help=f"Current investigation · {title}" if active else title,
                    key=f"history_{token}",
                    on_click=on_select,
                    args=(thread_id,),
                    type="tertiary",
                    width="stretch",
                    wrap=False,
                )
        count = len(investigations)
        st.caption(f"{count} saved investigation{'s' if count != 1 else ''}")


def display_welcome(on_select):
    st.html(
        '<section class="welcome"><div class="welcome-mark">' + LOGO + '</div>'
        '<p class="eyebrow">VERDICT AI</p>'
        '<h1>What would you like to investigate?</h1>'
        '<p class="welcome-description">Verify claims, research topics, and explore evidence'
        '<br>with an AI research and fact-checking assistant.</p></section>'
    )
    with st.container(key="suggestions", gap="small"):
        with st.grid(2, min_column_width=270, gap="small"):
            for index, (category, icon, question) in enumerate(SUGGESTIONS):
                st.button(
                    f"**{category}**\n\n{question}",
                    icon=f":material/{icon}:",
                    key=f"suggestion_{index}",
                    on_click=on_select,
                    args=(question,),
                    width="stretch",
                    wrap=True,
                )


def display_ai_response(message, key="response", evidence=None):
    """Use original investigation metadata; old/plain replies remain text."""
    metadata = message.additional_kwargs.get("investigation")
    if (not isinstance(metadata, dict) or not isinstance(metadata.get("verdict"), str)
            or metadata["verdict"] not in VERDICT_STYLES):
        text = message_text(message)
        if text:
            st.markdown(text)
        return

    verdict = metadata["verdict"]
    style, description, icon = VERDICT_STYLES[verdict]
    sources = metadata.get("sources")
    sources = sources if isinstance(sources, list) else []
    links = source_links(sources, evidence)
    count = metadata.get("evidence_count")
    evidence_label = str(count) if type(count) is int and count >= 0 else "Not recorded"

    with st.container(key=f"verdict_{style}_{key}", border=True, gap="small"):
        # Dynamic HTML text is escaped. Explanations use safe native Markdown.
        st.html(
            f'<div class="verdict-heading {style}"><span class="verdict-badge">'
            f'<span class="material-symbols-rounded" aria-hidden="true">{icon}</span>'
            f'{escape(verdict)}</span><span class="result-label">EVIDENCE ASSESSMENT</span></div>'
            f'<p class="verdict-description">{description}</p>'
            '<div class="result-stats">'
            f'<span><strong>{evidence_label}</strong> evidence collected</span>'
            f'<span><strong>{len(sources)}</strong> sources cited</span></div>'
        )
        explanation = metadata.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            st.markdown(explanation)
        else:
            st.caption("No explanation was included with this result.")

        if links:
            with st.expander(
                f"View sources · {len(links)}", icon=":material/link:", key=f"sources_{key}"
            ):
                st.caption("Original references cited in this assessment")
                for link in links:
                    with st.container(key=f"source_{key}_{link['number']}", gap="xsmall"):
                        title = link.get("title") or link["domain"]
                        st.link_button(
                            f"[{link['number']:02d}]  {plain_label(title)}",
                            link["url"],
                            key=f"source_link_{key}_{link['number']}",
                            icon=":material/open_in_new:",
                            icon_position="right",
                            width="stretch",
                            wrap=True,
                            help=link["url"],
                        )
                        if link.get("title"):
                            st.caption(link["domain"])
                        if link.get("description"):
                            st.caption(link["description"])
        if len(links) != len(sources):
            st.caption("Some source links could not be displayed because their URLs are invalid.")
        warning = metadata.get("error")
        if isinstance(warning, str) and warning.strip():
            st.warning(warning, icon=":material/warning:")


def display_message(message, key, evidence=None):
    if isinstance(message, HumanMessage):
        with st.chat_message("user", avatar=":material/person:"):
            with st.container(key=f"message_user_{key}", gap="xsmall"):
                st.caption("YOU")
                st.markdown(message_text(message))
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant", avatar=":material/policy:"):
            st.caption("VERDICT AI")
            display_ai_response(message, f"message_{key}", evidence)


class InvestigationTimeline:
    """Show execution summaries only, driven by actual node/tool events."""

    def __init__(self):
        self.panel = st.status("Investigating your question", expanded=True)
        self.steps = {}
        self.states = {}
        self.round = 0
        self.step("analysis", "Analyzing the question", complete=False)

    def step(self, key, label, complete=True, failed=False):
        state = "error" if failed else "complete" if complete else "running"
        if key not in self.steps:
            self.steps[key] = self.panel.status(label, type="step", state=state)
        else:
            self.steps[key].update(label=label, state=state)
        self.states[key] = state

    def tool_event(self, data):
        if not isinstance(data, str):
            return
        # Recognize only the backend's public execution messages. Arbitrary
        # custom/model content must never appear in an execution timeline.
        searching = re.search(r"Searching (Tavily|Wikipedia)\.\.\.", data)
        returned = re.search(r"(Tavily|Wikipedia) returned (\d+) results", data)
        failed = re.search(r"(Tavily|Wikipedia) search failed", data)
        if searching:
            tool = searching[1]
            self.step(f"tool_{self.round}_{tool}", f"Searching {tool}", complete=False)
        elif returned:
            tool, count = returned.groups()
            self.step(f"tool_{self.round}_{tool}", f"{tool} · {count} results returned")
        elif failed:
            tool = failed[1]
            self.step(f"tool_{self.round}_{tool}", f"{tool} search failed", failed=True)

    def node_event(self, node, update):
        if node == "analyzer":
            self.step("analysis", "Question analyzed")
            if update.get("needs_research"):
                self.step("query", "Research query generated")
                query = update.get("search_query")
                if isinstance(query, str) and query:
                    self.steps["query"].caption(query)
        elif node == "investigator":
            evidence = update.get("evidence", [])
            self.step(f"evidence_{self.round}", f"{len(evidence)} evidence items collected")
            if update.get("error"):
                self.panel.warning(update["error"])
            self.step(f"evaluation_{self.round}", "Evaluating evidence", complete=False)
        elif node == "evaluator":
            self.step(f"evaluation_{self.round}", "Evidence evaluated", failed=bool(update.get("error")))
            if update.get("error"):
                self.panel.warning(update["error"])
        elif node == "retry":
            self.round += 1
            self.step(f"retry_{self.round}", "Research retried with a revised query")
            query = update.get("search_query")
            if isinstance(query, str) and query:
                self.steps[f"retry_{self.round}"].caption(query)
        elif node == "responder":
            self.step("response", "Final response generated")

    def finish(self):
        self.panel.update(label="Execution complete · View investigation timeline", state="complete", expanded=False)

    def fail(self):
        for key, step in self.steps.items():
            if self.states[key] == "running":
                step.update(state="error")
                self.states[key] = "error"
        self.panel.update(label="Investigation incomplete", state="error", expanded=True)
