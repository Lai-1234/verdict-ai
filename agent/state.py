from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):

    # Conversation history
    messages: Annotated[list[BaseMessage], add_messages]

    # User input
    claim: str

    # Research planning
    search_query: str
    needs_research: bool
    is_prediction: bool

    # Collected information
    evidence: list[dict]

    # Fact verification
    verdict: str
    explanation: str
    sources: list[str]

    # Workflow management
    retry_count: int
    error: str