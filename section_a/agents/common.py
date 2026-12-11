import json
import re

from langchain_core.messages import AIMessage, ToolCall

from utils.security import contains_unmasked_aadhaar


class AgentError(Exception):
    """Raised when an agent cannot complete its task."""


class EvidenceError(AgentError):
    """Raised when case evidence is unavailable or invalid."""


def tool_request(calls: list[ToolCall]) -> AIMessage:
    """Replay only validated calls and their correlation IDs."""
    ids = [call["id"] for call in calls]
    if len(set(ids)) != len(ids) or any(
        not token or contains_unmasked_aadhaar(token) for token in ids
    ):
        raise AgentError("Invalid model tool correlation ID")
    return AIMessage(content="", tool_calls=calls)


def parse_json(content: str) -> dict:

    if not isinstance(content, str):
        raise AgentError("Expected textual JSON response")

    content = content.strip()

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        content,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        content = match.group(1)

    try:
        result = json.loads(content)

    except json.JSONDecodeError:
        raise AgentError("Model returned invalid JSON") from None

    if not isinstance(result, dict):
        raise AgentError("Expected a JSON object")

    return result
