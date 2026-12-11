import argparse
import asyncio
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TypedDict
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.graph import run_case
from app.llm import get_llm
from app.mcp_client import MCPClient
from app.state import CaseInput
from utils.rules import parse_datetime
from utils.security import sanitize
from utils.tracing import TraceLogger, validate_trace_case_id


class RequestInput(BaseModel):
    model_config = ConfigDict(strict=True)

    text: str
    as_of: str | None = None

    @field_validator("as_of")
    @classmethod
    def valid_reference_date(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("Omit as_of to use the current time")
        parse_datetime(value)
        return value


class CaseResult(TypedDict):
    case_id: str
    status: str
    final_answer: dict
    citations: list[str]


def _parse_line(
    raw: bytes, line_no: int, used_ids: set[str]
) -> tuple[str | None, CaseInput | None, str]:
    try:
        record = json.loads(raw.decode("utf-8-sig" if line_no == 1 else "utf-8"))
    except (ValueError, RecursionError):
        record = None
    if not isinstance(record, dict):
        return None, None, "Input line must be a valid UTF-8 JSON object."

    case_id = record.get("case_id")
    try:
        validate_trace_case_id(case_id)
    except ValueError:
        return None, None, "A valid case ID is required."
    identity = case_id.casefold()
    if identity in used_ids:
        return None, None, "This case ID already appears in the input."
    used_ids.add(identity)

    try:
        request = RequestInput.model_validate(record.get("input"))
        request.text.encode("utf-8")
    except (ValidationError, UnicodeError):
        return (
            case_id,
            None,
            "Input must contain text and a valid as_of date if provided.",
        )
    case: CaseInput = {"case_id": case_id, "user_input": request.text}
    if request.as_of is not None:
        case["as_of"] = request.as_of
    return case_id, case, ""


def _abstained(case_id: str, reason: str) -> CaseResult:
    return {
        "case_id": case_id,
        "status": "abstained",
        "final_answer": {"reason": reason},
        "citations": [],
    }


def _rejected_row(
    trace: TraceLogger, case_id: str, code: str, reason: str
) -> CaseResult:
    try:
        trace.log("orchestrator", "error", args={"code": code}, status="failed")
        trace.log(
            "orchestrator",
            "final",
            args={"code": code, "reason": reason},
            status="abstained",
        )
    except OSError:
        reason = "Verification could not write the required case trace."
    return _abstained(case_id, reason)


async def _process_line(
    row: tuple[str, CaseInput | None, str],
    source: Path,
    output: Path,
    llm: BaseChatModel,
    mcp: MCPClient,
) -> CaseResult:
    case_id, case, reason = row
    trace_path = output / "traces" / f"{case_id}.jsonl"
    try:
        if trace_path.exists() and trace_path.samefile(source):
            raise OSError("Trace path refers to the input file")
        trace = TraceLogger(case_id, output)
    except OSError:
        return _abstained(
            case_id, "Verification could not create the required case trace."
        )

    if case is None:
        return _rejected_row(trace, case_id, "invalid_input", reason)

    try:
        result = await run_case(case, llm, mcp, trace)
        return {
            "case_id": case_id,
            "status": result["status"],
            "final_answer": result["final_answer"],
            "citations": result["citations"],
        }
    except Exception:  # noqa: BLE001 - Keep each case isolated at the batch boundary.
        return _rejected_row(
            trace, case_id, "internal_error", "Verification could not complete."
        )


async def run_batch(
    source: Path, output: Path, *, llm: BaseChatModel | None = None
) -> None:
    source = source.resolve()
    output = output.resolve()
    results = output / "results.jsonl"
    if source == results.resolve() or source.is_relative_to(output / "traces"):
        raise ValueError("Input overlaps the output files")
    used_ids: set[str] = set()
    temporary_path = None
    try:
        with source.open("rb") as lines:
            if llm is None:
                llm = get_llm()
            async with MCPClient() as mcp:
                output.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", newline="\n", dir=output, delete=False
                ) as staged:
                    temporary_path = Path(staged.name)
                    for line_no, raw in enumerate(lines, start=1):
                        case_id, case, reason = _parse_line(raw, line_no, used_ids)
                        if case_id is None:
                            case_id = f"invalid-line-{line_no}-row-{uuid4().hex[:8]}"
                            used_ids.add(case_id.casefold())
                        result = await _process_line(
                            (case_id, case, reason), source, output, llm, mcp
                        )
                        staged.write(
                            json.dumps(
                                sanitize(result), ensure_ascii=False, allow_nan=False
                            )
                            + "\n"
                        )
        temporary_path.replace(results)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        super().error("invalid arguments; use --help for the command syntax")


def main(argv: list[str] | None = None) -> int:
    parser = _ArgumentParser(description="Verify Kosh Finance loan applications.")
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to the input JSONL file"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for results and traces"
    )
    args = parser.parse_args(argv)
    try:
        asyncio.run(run_batch(args.input, args.output))
    except Exception:  # noqa: BLE001 - Report a fixed message for run-level failures.
        print(
            "Batch failed. Check input, output, model configuration, and MCP startup.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
