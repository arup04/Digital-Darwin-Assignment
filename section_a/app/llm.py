import logging
import os

from dotenv import load_dotenv
from langchain_core.globals import set_debug
from langchain_openai import ChatOpenAI
from langsmith import tracing_context

from app.config import BASE_DIR


def get_llm() -> ChatOpenAI:
    """Create a configurable OpenAI-compatible model."""

    load_dotenv(BASE_DIR / ".env")
    required_variables = [
        "LLM_BASE_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
    ]

    for variable in required_variables:
        if not os.getenv(variable):
            raise ValueError(f"Missing environment variable: {variable}")

    set_debug(False)
    for namespace in ("openai", "httpx", "httpcore"):
        logging.getLogger(namespace).setLevel(logging.WARNING)
    return ChatOpenAI(
        model=os.environ["LLM_MODEL"],
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
        temperature=0,
        timeout=60,
        max_retries=0,
        verbose=False,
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
            raise LLMCallLimitError("Maximum LLM calls per case exceeded")

        self.calls += 1

        with tracing_context(enabled=False):
            return await model.ainvoke(messages)
