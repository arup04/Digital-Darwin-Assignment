import json
from pathlib import Path

from utils.security import sanitize, validate_file_id


def validate_trace_case_id(case_id: object) -> None:
    validate_file_id(case_id, ".jsonl")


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
