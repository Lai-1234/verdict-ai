"""Verdict AI's Streamlit frontend; the investigation graph lives in agent/."""

from pathlib import Path
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.graph import build_graph
from frontend import (
    InvestigationTimeline,
    display_ai_response,
    display_brand,
    display_history,
    display_message,
    display_welcome,
    display_workspace_header,
    get_investigation_history,
    message_text,
    widget_token,
)


st.set_page_config(
    page_title="Verdict AI · Research. Verify. Discover.",
    page_icon=":material/policy:",
    layout="wide",
    initial_sidebar_state="auto",
)

APP_DIR = Path(__file__).resolve().parent
st.html(APP_DIR / "styles.css")

# A fresh browser session opens a blank case. Existing IDs are never rewritten.
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


def new_investigation():
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.pop("suggested_question", None)


def load_investigation(thread_id):
    st.session_state.thread_id = thread_id
    st.session_state.pop("suggested_question", None)


def select_suggestion(question):
    # The callback runs before the next render, so the welcome screen disappears
    # and the suggestion follows exactly the same path as typed input.
    st.session_state.suggested_question = question


with st.sidebar:
    display_brand()
    with st.container(key="new_investigation_action"):
        st.button(
            "New investigation",
            icon=":material/add:",
            type="primary",
            width="stretch",
            key="new_investigation",
            on_click=new_investigation,
        )
    history_slot = st.empty()

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# Keep the existing SQLite checkpointer and graph streaming protocol intact.
# Only normal LangGraph operations write conversation checkpoints.
with SqliteSaver.from_conn_string(str(APP_DIR / "memory.db")) as memory:
    graph = build_graph(checkpointer=memory)
    saved_state = graph.get_state(config)
    messages = saved_state.values.get("messages", [])
    investigations = get_investigation_history(graph, memory)

    with st.bottom.container(horizontal_alignment="center"):
        with st.container(width=940, key="composer", gap="xsmall"):
            typed_input = st.chat_input(
                "Enter a claim or research question…",
                key="investigation_input",
                submit_mode="disable",
            )
            st.caption(
                "Evidence first. Review the sources and consider uncertainty.",
                text_alignment="center",
            )

    # Always consume the pending click, even if typed input also arrives.
    # Later Streamlit reruns must not submit the same suggestion again.
    suggested_input = st.session_state.pop("suggested_question", None)
    user_input = typed_input or suggested_input
    user_input = user_input.strip() if isinstance(user_input, str) else ""

    with st.container(horizontal_alignment="center"):
        with st.container(width=940, key="workspace"):
            display_workspace_header()

            if not messages and not user_input:
                display_welcome(select_suggestion)
            elif messages:
                title = next(
                    (message_text(item) for item in messages if isinstance(item, HumanMessage)),
                    "Investigation",
                )
                with st.container(key="conversation_title", gap="xsmall"):
                    st.caption("CURRENT INVESTIGATION")
                    st.subheader(title, anchor=False)

            for index, message in enumerate(messages):
                # The checkpoint's evidence belongs to its latest answer only.
                evidence = saved_state.values.get("evidence", []) if index == len(messages) - 1 else []
                display_message(message, widget_token(st.session_state.thread_id, index), evidence)

            if user_input:
                token = widget_token(st.session_state.thread_id, len(messages))
                display_message(HumanMessage(content=user_input), token)

                with st.chat_message("assistant", avatar=":material/policy:"):
                    st.caption("VERDICT AI")
                    # A stable frontend hook styles the live panel without
                    # changing any of the graph's execution events.
                    with st.container(key=f"investigation_progress_{token}"):
                        timeline = InvestigationTimeline()
                    answer = None
                    latest_evidence = []

                    try:
                        for event in graph.stream(
                            {"messages": [HumanMessage(content=user_input)]},
                            config=config,
                            stream_mode=["updates", "custom"],
                            version="v2",
                        ):
                            if event["type"] == "custom":
                                timeline.tool_event(event["data"])
                            elif event["type"] == "updates":
                                for node, update in event["data"].items():
                                    if not update or not isinstance(update, dict):
                                        continue
                                    timeline.node_event(node, update)
                                    if node == "investigator":
                                        latest_evidence = update.get("evidence", [])
                                    if node == "responder":
                                        answer = next(
                                            (item for item in reversed(update.get("messages", []))
                                             if isinstance(item, AIMessage)),
                                            None,
                                        )

                        if answer is not None:
                            timeline.finish()
                            # Render the actual new answer, not a history-loop variable.
                            display_ai_response(answer, f"reply_{token}", latest_evidence)
                        else:
                            timeline.fail()
                            st.warning("No response was generated. Please try your question again.")

                    except Exception as error:
                        timeline.fail()
                        st.error(
                            f"The investigation could not finish ({type(error).__name__}). "
                            "Please check your connection and API configuration, then try again."
                        )

                investigations = get_investigation_history(graph, memory)

    # Render history once per run to avoid duplicate widget keys. A full rerun
    # after answering would discard the live timeline, so only fill this slot.
    with history_slot.container():
        display_history(investigations, st.session_state.thread_id, load_investigation)
