import json
from pathlib import Path
from typing import Any

from utils.security import redact_aadhaar


def sanitize(value: Any) -> Any:
    """Recursively redact sensitive identifiers."""

    if isinstance(value, str):
        return redact_aadhaar(value)

    if isinstance(value, dict):
        return {
            redact_aadhaar(str(key)): sanitize(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]

    if isinstance(value, int) and not isinstance(value, bool):
        return redact_aadhaar(str(value)) if len(str(value)) == 12 else value

    return value


class TraceLogger:

    def __init__(self, case_id: str, output_dir: Path):

        trace_dir = Path(output_dir) / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)

        if (
            not case_id
            or case_id in {".", ".."}
            or any(char in case_id for char in '/\\:*?"<>|')
        ):
            raise ValueError("Invalid case ID")

        self.path = trace_dir / f"{case_id}.jsonl"
        self.step = 0

        self.path.write_text("", encoding="utf-8")

    def log(
        self,
        agent: str,
        event: str,
        tool: str | None = None,
        args: dict | None = None,
        status: str = "success",
        latency_ms: float = 0,
    ):

        self.step += 1

        entry = {
            "step": self.step,
            "agent": agent,
            "event": event,
            "tool": tool,
            "args": args or {},
            "status": status,
            "latency_ms": round(latency_ms, 2),
        }

        with self.path.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    sanitize(entry),
                    ensure_ascii=False,
                ) + "\n"
            )