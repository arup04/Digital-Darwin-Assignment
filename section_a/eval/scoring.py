import json
from collections import defaultdict
from pathlib import Path

TRACE_FIELDS = {"step", "agent", "event", "tool", "args", "status", "latency_ms"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("JSONL rows must be objects")
    return rows


def _trace_facts(trace: list[dict]) -> dict:
    agents = set()
    tools = defaultdict(set)
    retrieved = set()
    tool_errors = defaultdict(list)
    calls = None
    for step, event in enumerate(trace, start=1):
        if TRACE_FIELDS - event.keys() or event["step"] != step:
            raise ValueError("Trace fields or step order are invalid")
        args = event["args"]
        if "llm_calls" in args:
            calls = args["llm_calls"]
        if event["event"] == "delegate":
            agents.add(args["to"])
        elif event["event"] == "tool_call":
            tools[event["agent"]].add(event["tool"])
        elif event["event"] == "tool_result" and event["status"] == "success":
            retrieved.update(args.get("source_ids", []))
        elif event["event"] == "error" and event["tool"]:
            tool_errors[event["tool"]].append((args["attempt"], event["status"]))
    if (
        not trace
        or trace[-1]["agent"] != "orchestrator"
        or trace[-1]["event"] != "final"
    ):
        raise ValueError("Trace has no orchestrator final event")
    return {
        "agents": agents,
        "tools": tools,
        "retrieved": retrieved,
        "failed_tools": {
            tool
            for tool, errors in tool_errors.items()
            if errors[-2:] == [(1, "retrying"), (2, "failed")]
        },
        "failure": trace[-1]["args"].get("code"),
        "status": trace[-1]["status"],
        "llm_calls": calls,
    }


def _answer_mismatches(expected: dict, result: dict, failure: str | None) -> list[str]:
    if expected["status"] != result["status"]:
        return ["status"]
    answer = result["final_answer"]
    if result["status"] == "abstained":
        return (
            []
            if answer.get("reason", "").strip() and failure == expected["failure"]
            else ["reason"]
        )
    if result["status"] == "needs_clarification":
        return [] if answer.get("question", "").strip().endswith("?") else ["question"]
    expected_answer = expected["final_answer"]
    fields = [key for key, value in expected_answer.items() if answer.get(key) != value]
    if not 1 <= len(answer.get("officer_note", "").split()) <= 100:
        fields.append("officer_note")
    return fields


def score_case(expected: dict, result: dict, trace: list[dict]) -> dict:
    facts = _trace_facts(trace)
    if facts["status"] != result["status"]:
        raise ValueError("Result status does not match the final trace")
    mismatches = _answer_mismatches(expected, result, facts["failure"])
    expected_tools = expected["tools"]
    observed_tools = facts["tools"]
    valid_tools = all(
        all(
            observed_tools.get(agent, set()).intersection(options) for options in groups
        )
        and observed_tools.get(agent, set())
        <= {tool for group in groups for tool in group}
        for agent, groups in expected_tools.items()
    )
    expected_failures = set(expected.get("failure_tools", []))
    tools_correct = (
        valid_tools
        and observed_tools.keys() <= expected_tools.keys()
        and (
            bool(facts["failed_tools"] & expected_failures)
            if expected_failures
            else not facts["failed_tools"]
        )
    )
    citations = result["citations"]
    citations_correct = (
        len(citations) == len(set(citations))
        and set(citations) == set(expected["citations"])
        and set(citations) <= facts["retrieved"]
    )
    return {
        "case_id": expected["case_id"],
        "expected_status": expected["status"],
        "status": result["status"],
        "expected_decision": expected.get("final_answer", {}).get("decision"),
        "decision": result["final_answer"].get("decision"),
        "reason_codes": result["final_answer"].get("reason_codes", []),
        "failure": facts["failure"],
        "answer_correct": not mismatches,
        "answer_mismatches": mismatches,
        "sub_agents_correct": facts["agents"] == set(expected["agents"]),
        "tools_correct": tools_correct,
        "citations_correct": citations_correct,
        "agents": sorted(facts["agents"]),
        "tools": {
            agent: sorted(tools) for agent, tools in sorted(observed_tools.items())
        },
        "llm_calls": facts["llm_calls"],
    }


def _metric(correct: int, total: int) -> dict:
    return {
        "correct": correct,
        "total": total,
        "score": correct / total if total else None,
    }


def score_run(expected: list[dict], results: list[dict], traces_dir: Path) -> dict:
    if [row["case_id"] for row in results] != [row["case_id"] for row in expected]:
        raise ValueError("Evaluation results do not match the ordered case IDs")
    cases = [
        score_case(
            standard, result, read_jsonl(traces_dir / f"{standard['case_id']}.jsonl")
        )
        for standard, result in zip(expected, results, strict=True)
    ]
    abstentions = [case for case in cases if case["expected_status"] == "abstained"]
    return {
        "case_count": len(cases),
        "answer_accuracy": _metric(
            sum(case["answer_correct"] for case in cases), len(cases)
        ),
        "correct_abstained_answers": {
            **_metric(
                sum(case["answer_correct"] for case in abstentions), len(abstentions)
            ),
            "unexpected": sum(
                case["status"] == "abstained" and case["expected_status"] != "abstained"
                for case in cases
            ),
        },
        "sub_agent_accuracy": _metric(
            sum(case["sub_agents_correct"] for case in cases), len(cases)
        ),
        "tool_choice_accuracy": _metric(
            sum(case["tools_correct"] for case in cases), len(cases)
        ),
        "citation_accuracy": _metric(
            sum(case["citations_correct"] for case in cases), len(cases)
        ),
        "per_case": cases,
    }
