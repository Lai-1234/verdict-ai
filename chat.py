from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage

from agent.graph import build_graph


def main():

    print("=" * 60)
    print("VERDICT AI - RESEARCH ASSISTANT")
    print("=" * 60)

    # Get the conversation identifier
    thread_id = input("Enter investigation ID: ").strip()

    if not thread_id:
        thread_id = "case_001"

    # Configure the conversation
    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # Create SQLite persistent memory
    with SqliteSaver.from_conn_string("memory.db") as memory:

        # Build the graph with persistent memory
        graph = build_graph(checkpointer=memory)

        # Retrieve existing conversation
        saved_state = graph.get_state(config)

        previous_messages = saved_state.values.get(
            "messages", []
        )

        print(f"\nInvestigation ID: {thread_id}")

        print(
            f"Previous messages: {len(previous_messages)}"
        )

        print("Type 'exit' to end the conversation.\n")

        # Continuous conversation loop
        while True:

            user_input = input("You: ").strip()

            # Exit the application
            if user_input.lower() in ["exit", "quit"]:
                print("Conversation saved. Goodbye!")
                break

            # Handle empty input
            if not user_input:
                print("Please enter a question.")
                continue

            try:

                # Execute the LangGraph agent
                result = graph.invoke(
                    {
                        "messages": [
                            HumanMessage(content=user_input)
                        ]
                    },
                    config=config
                )

                # Retrieve the latest AI response
                answer = result["messages"][-1].content

                print("\n" + "=" * 60)
                print("VERDICT AI")
                print("=" * 60)

                print(answer)

                print("\n" + "-" * 60)

            except Exception as error:

                print(
                    f"An error occurred: {type(error).__name__}"
                )

                print("Please try again.")


if __name__ == "__main__":
    main()