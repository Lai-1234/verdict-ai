import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


def main():
    """Manually test the Google Gemini API connection."""

    # Load environment variables
    load_dotenv()

    # Retrieve the API key
    api_key = os.getenv("GOOGLE_API_KEY")

    # Check whether the API key exists
    if not api_key:
        raise ValueError("Google API key is missing!")

    # Initialize the Gemini model
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )

    # Send a question to Gemini
    response = llm.invoke(
        "What is artificial intelligence? Explain in two sentences."
    )

    # Display the response
    print(response.text)


if __name__ == "__main__":
    main()