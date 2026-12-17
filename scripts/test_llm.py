"""Check that the LLM API key works before building the agent."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


def main() -> None:
    load_dotenv()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)

    response = llm.invoke("Reply with exactly: LLM connection works")
    print(response.content)


if __name__ == "__main__":
    main()