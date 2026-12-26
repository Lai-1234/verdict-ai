import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Retrieve Google API key
api_key = os.getenv("GOOGLE_API_KEY")

# Validate API key
if not api_key:
    raise ValueError("Google API key is missing!")

# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)