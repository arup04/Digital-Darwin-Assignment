import json
from pathlib import Path, PureWindowsPath
from typing import Any

from utils.security import contains_unmasked_aadhaar, redact_aadhaar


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


def validate_trace_case_id(case_id: object) -> None:
    if (
        not isinstance(case_id, str)
        or not case_id.strip()
        or case_id in {".", ".."}
        or any(char in '/\\:*?"<>|' or ord(char) < 32 for char in case_id)
        or contains_unmasked_aadhaar(case_id)
        or PureWindowsPath(f"{case_id}.jsonl").is_reserved()
    ):
        raise ValueError("Invalid case ID")
    if len(f"{case_id}.jsonl".encode()) > 255:
        raise ValueError("Case ID is too long for a trace filename")


class TraceLogger:
    def __init__(self, case_id: str, output_dir: Path):
        validate_trace_case_id(case_id)
        trace_dir = Path(output_dir).resolve() / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        if trace_dir.is_symlink() or trace_dir.resolve() != trace_dir:
            raise OSError("Trace directory must be inside the output directory")
        self.path = trace_dir / f"{case_id}.jsonl"
        if self.path.is_symlink():
            raise OSError("Trace file cannot be a symbolic link")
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