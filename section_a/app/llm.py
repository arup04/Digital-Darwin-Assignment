import os

from langchain_openai import ChatOpenAI

from app.config import BASE_DIR
from dotenv import load_dotenv


load_dotenv(BASE_DIR / ".env")


def get_llm() -> ChatOpenAI:
    """Create a configurable OpenAI-compatible model."""

    required_variables = [
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
    ]

    for variable in required_variables:

        if not os.getenv(variable):
            raise ValueError(
                f"Missing environment variable: {variable}"
            )

    return ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        temperature=0,
        timeout=60,
        max_retries=0,
    )

class LLMCallLimitError(Exception):
    """Raised when the per-case LLM budget is exhausted."""


class LLMBudget:

    MAX_CALLS = 10

    def __init__(self):

        self.calls = 0

    @property
    def remaining(self) -> int:

        return self.MAX_CALLS - self.calls

    async def invoke(self, model, messages):

        if self.calls >= self.MAX_CALLS:

            raise LLMCallLimitError(
                "Maximum LLM calls per case exceeded"
            )

        self.calls += 1

        return await model.ainvoke(messages)