from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage

from agent.state import AgentState

from agent.nodes import (
    analyzer_node,
    investigator_node,
    evaluator_node,
    responder_node
)


# Decide whether research is required
def route_after_analysis(state: AgentState) -> str:

    if state["needs_research"]:
        return "investigator"

    return "responder"


# Decide whether another investigation is needed
def route_after_evaluation(state: AgentState) -> str:

    # Avoid retries for uncertain future outcomes
    if state.get("is_prediction", False):
        return "responder"

    if (
        state["verdict"] == "INSUFFICIENT EVIDENCE"
        and state["retry_count"] < 1
        and state.get("error") != "Evidence evaluation failed."
    ):
        return "retry"

    return "responder"


# Prepare a revised research query
def retry_node(state: AgentState) -> dict:

    print("Insufficient evidence. Retrying research...")

    return {
        "retry_count": state["retry_count"] + 1,
        "search_query": (
            f"{state['search_query']} "
            "authoritative sources research evidence"
        )
    }


# Create the graph
def build_graph(checkpointer=None):

    # Initialize the workflow
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("analyzer", analyzer_node)
    builder.add_node("investigator", investigator_node)
    builder.add_node("evaluator", evaluator_node)
    builder.add_node("responder", responder_node)
    builder.add_node("retry", retry_node)

    # Define the starting point
    builder.add_edge(START, "analyzer")

    # Conditional routing after analysis
    builder.add_conditional_edges(
        "analyzer",
        route_after_analysis,
        {
            "investigator": "investigator",
            "responder": "responder"
        }
    )

    # Connect investigator to evaluator
    builder.add_edge("investigator", "evaluator")

    # Conditional routing after evaluation
    builder.add_conditional_edges(
        "evaluator",
        route_after_evaluation,
        {
            "retry": "retry",
            "responder": "responder"
        }
    )

    # Connect retry back to investigation
    builder.add_edge("retry", "investigator")

    # Define the ending point
    builder.add_edge("responder", END)

    # Compile the workflow
    return builder.compile(checkpointer=checkpointer)


# Test the LangGraph workflow
if __name__ == "__main__":

    graph = build_graph()

    print("=" * 60)
    print("VERDICT AI - LANGGRAPH TEST")
    print("=" * 60)

    user_input = input("Enter a claim or question: ")

    result = graph.invoke({
        "messages": [
            HumanMessage(content=user_input)
        ]
    })

    print("\n" + "=" * 60)
    print("FINAL RESULT")
    print("=" * 60)

    print(result["messages"][-1].content)