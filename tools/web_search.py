import os
from dotenv import load_dotenv
from tavily import TavilyClient

# Load environment variables
load_dotenv()

# Retrieve the Tavily API key
api_key = os.getenv("TAVILY_API_KEY")

# Validate the API key
if not api_key:
    raise ValueError("Tavily API key is missing!")

# Create a Tavily client
client = TavilyClient(api_key=api_key)


# Create a reusable web search function
def web_search(query: str) -> list[dict]:

    response = client.search(
        query=query,
        search_depth="basic",
        max_results=3
    )

    return response["results"]


# Test our search function
if __name__ == "__main__":

    results = web_search(
        "Do humans only use 10 percent of their brains?"
    )

    for result in results:
        print("Title:", result["title"])
        print("URL:", result["url"])
        print("Content:", result["content"])
        print("-" * 60)