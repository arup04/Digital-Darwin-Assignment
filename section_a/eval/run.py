import argparse
import asyncio
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from time import monotonic, perf_counter

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from openai import APIStatusError

from app.config import BASE_DIR
from app.llm import get_llm
from app.run import run_batch
from eval.scoring import read_jsonl, score_run
from utils.security import sanitize
from utils.tracing import validate_trace_case_id

INPUT = BASE_DIR / "data" / "eval_cases.jsonl"
EXPECTED = BASE_DIR / "data" / "eval_expected.jsonl"
REPORT = BASE_DIR / "eval" / "results.json"
RAW_RUNS = BASE_DIR / "out" / "eval"


class RequestPacer(AsyncCallbackHandler):
    """Space evaluation requests across cases without adding model retries."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.next_request = 0.0
        self.provider_errors: Counter[int] = Counter()

    async def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        wait = self.next_request - monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        self.next_request = monotonic() + self.seconds

    async def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        if not response.generations or not response.generations[0]:
            return
        message = getattr(response.generations[0][0], "message", None)
        headers = (
            message.response_metadata.get("headers", {}) if message is not None else {}
        )
        limit = str(headers.get("x-ratelimit-limit-tokens", ""))
        remaining = str(headers.get("x-ratelimit-remaining-tokens", ""))
        if not limit.isdecimal() or not remaining.isdecimal():
            return
        recent_usage = (message.usage_metadata or {}).get("total_tokens", 0)
        reserve = min(int(limit) // 2, max(1600, 2 * recent_usage))
        if int(remaining) < reserve:
            self._defer(read_delay(headers.get("x-ratelimit-reset-tokens"), 30))

    async def on_llm_error(self, error: BaseException, **kwargs) -> None:
        if isinstance(error, APIStatusError):
            self.provider_errors[error.status_code] += 1
            if error.status_code == 429 and self.seconds:
                self._defer(read_delay(error.response.headers.get("retry-after"), 30))

    def _defer(self, seconds: float) -> None:
        self.next_request = max(self.next_request, monotonic() + min(60, seconds + 0.5))


def read_delay(value: str | None, fallback: float) -> float:
    match = re.fullmatch(r"(?:(\d+)m)?(\d+(?:\.\d+)?)s?", value or "")
    if match:
        return int(match[1] or 0) * 60 + float(match[2])
    return fallback


def _save_report(report: dict, destination: Path) -> None:
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False
    ) as staged:
        temporary = Path(staged.name)
        try:
            staged.write(
                json.dumps(sanitize(report), ensure_ascii=False, indent=2) + "\n"
            )
        except OSError:
            staged.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


async def evaluate(request_interval: float) -> dict:
    started = perf_counter()
    inputs = read_jsonl(INPUT)
    expected = read_jsonl(EXPECTED)
    ids = [row["case_id"] for row in inputs]
    if (
        len(ids) != 20
        or len(set(ids)) != 20
        or ids != [row["case_id"] for row in expected]
    ):
        raise ValueError("Evaluation requires 20 aligned, unique cases")
    for case_id in ids:
        validate_trace_case_id(case_id)
    pacer = RequestPacer(request_interval)
    llm = get_llm().model_copy(
        update={
            "callbacks": [pacer],
            "include_response_headers": bool(request_interval),
        }
    )
    RAW_RUNS.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=RAW_RUNS))
    print(f"Running {len(ids)} cases with the configured model.", flush=True)
    await run_batch(INPUT, output, llm=llm)
    report = score_run(
        expected, read_jsonl(output / "results.jsonl"), output / "traces"
    )
    report["llm_model"] = llm.model_name
    report["request_interval_seconds"] = request_interval
    report["provider_http_errors"] = dict(sorted(pacer.provider_errors.items()))
    report["elapsed_seconds"] = round(perf_counter() - started, 1)
    report["artifacts"] = output.relative_to(BASE_DIR).as_posix()
    _save_report(report, REPORT)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run and score the 20 Section A evaluation cases."
    )
    parser.add_argument(
        "--request-interval", type=float, default=3.5, metavar="SECONDS"
    )
    args = parser.parse_args()
    if not math.isfinite(args.request_interval) or args.request_interval < 0:
        parser.error("request interval must be a finite nonnegative number")
    try:
        report = asyncio.run(evaluate(args.request_interval))
    except Exception:  # noqa: BLE001 - Keep provider and input diagnostics out of the console.
        print(
            "Evaluation could not finish. Check the configuration and latest traces under out/eval.",
            file=sys.stderr,
        )
        return 1
    for name, metric in report.items():
        if isinstance(metric, dict) and "correct" in metric:
            print(f"{name}: {metric['correct']}/{metric['total']}")
    print(f"Wrote {REPORT.relative_to(BASE_DIR).as_posix()}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
