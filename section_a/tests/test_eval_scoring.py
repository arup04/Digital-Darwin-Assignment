import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from openai import RateLimitError

from eval import run
from eval.scoring import score_case, score_run


def event(agent, name, args=None, status="success", tool=None):
    return {
        "agent": agent,
        "event": name,
        "args": args or {},
        "status": status,
        "tool": tool,
        "latency_ms": 0,
    }


def sequenced(*events):
    return [{"step": step, **row} for step, row in enumerate(events, start=1)]


def test_scores_answer_and_executes_independent_citation_and_tool_checks():
    expected = {
        "case_id": "fixture",
        "status": "answered",
        "final_answer": {"decision": "approve", "reason_codes": [], "missing_docs": []},
        "citations": ["cases:fixture"],
        "agents": ["verifier_agent"],
        "tools": {"verifier_agent": [["case_get_context", "case_get"]]},
    }
    result = {
        "case_id": "fixture",
        "status": "answered",
        "final_answer": {**expected["final_answer"], "officer_note": "Approved."},
        "citations": ["cases:fixture"],
    }
    planned = event("orchestrator", "delegate", {"to": "verifier_agent"})
    chosen = event("verifier_agent", "tool_call", tool="case_get", status="started")
    sourced = event(
        "verifier_agent",
        "tool_result",
        {"source_ids": ["cases:fixture"]},
        tool="case_get",
    )
    final = event("orchestrator", "final", {"llm_calls": 7}, status="answered")
    good = score_case(expected, result, sequenced(planned, chosen, sourced, final))
    assert all(
        good[key]
        for key in (
            "answer_correct",
            "sub_agents_correct",
            "tools_correct",
            "citations_correct",
        )
    )
    assert good["llm_calls"] == 7

    extra_tool = event("verifier_agent", "tool_call", tool="case_history")
    unsupported_source = {**sourced, "args": {"source_ids": ["cases:different"]}}
    bad = score_case(
        expected,
        result,
        sequenced(planned, chosen, extra_tool, unsupported_source, final),
    )
    assert bad["answer_correct"] and bad["sub_agents_correct"]
    assert not bad["tools_correct"] and not bad["citations_correct"]


def test_expected_tool_failure_requires_the_retry_and_failure_category():
    expected = {
        "case_id": "missing",
        "status": "abstained",
        "failure": "tool_failure",
        "failure_tools": ["doc_get_text", "case_docs_get_text"],
        "citations": [],
        "agents": ["classifier_agent"],
        "tools": {"classifier_agent": [["doc_get_text", "case_docs_get_text"]]},
    }
    result = {
        "case_id": "missing",
        "status": "abstained",
        "citations": [],
        "final_answer": {"reason": "Lookup failed."},
    }
    delegate = event("orchestrator", "delegate", {"to": "classifier_agent"})
    chosen = event("classifier_agent", "tool_call", tool="doc_get_text")
    retry = event(
        "classifier_agent", "error", {"attempt": 1}, "retrying", "doc_get_text"
    )
    exhausted = event(
        "classifier_agent", "error", {"attempt": 2}, "failed", "doc_get_text"
    )
    final = event("orchestrator", "final", {"code": "tool_failure"}, status="abstained")
    facts = score_case(
        expected, result, sequenced(delegate, chosen, retry, exhausted, final)
    )
    assert facts["answer_correct"] and facts["tools_correct"]
    assert not score_case(
        expected, result, sequenced(delegate, chosen, exhausted, final)
    )["tools_correct"]
    wrong_final = {**final, "args": {"code": "model_failure"}}
    assert not score_case(
        expected, result, sequenced(delegate, chosen, retry, exhausted, wrong_final)
    )["answer_correct"]


def test_scoring_uses_all_cases_and_expected_abstention_denominator(tmp_path):
    expected = [
        {
            "case_id": "clarify",
            "status": "needs_clarification",
            "citations": [],
            "agents": [],
            "tools": {},
        },
        {
            "case_id": "missing",
            "status": "abstained",
            "failure": "insufficient_evidence",
            "citations": [],
            "agents": [],
            "tools": {},
        },
    ]
    results = [
        {
            "case_id": "clarify",
            "status": "abstained",
            "citations": [],
            "final_answer": {"reason": "Failed before clarification."},
        },
        {
            "case_id": "missing",
            "status": "abstained",
            "citations": [],
            "final_answer": {"reason": "Evidence incomplete."},
        },
    ]
    for name, code in (
        ("clarify", "model_failure"),
        ("missing", "insufficient_evidence"),
    ):
        final = event("orchestrator", "final", {"code": code}, status="abstained")
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps(sequenced(final)[0]), encoding="utf-8"
        )

    scores = score_run(expected, results, tmp_path)
    assert scores["answer_accuracy"] == {"correct": 1, "total": 2, "score": 0.5}
    assert scores["correct_abstained_answers"] == {
        "correct": 1,
        "total": 1,
        "score": 1,
        "unexpected": 1,
    }
    assert (
        scores["sub_agent_accuracy"]["total"]
        == scores["tool_choice_accuracy"]["total"]
        == 2
    )
    assert scores["citation_accuracy"]["score"] == 1
    with pytest.raises(ValueError, match="ordered case IDs"):
        score_run(expected, results[::-1], tmp_path)


@pytest.mark.asyncio
async def test_evaluation_pacer_defers_next_request_without_retrying(monkeypatch):
    monkeypatch.setattr(run, "monotonic", lambda: 100)
    pacer = run.RequestPacer(2.2)
    message = AIMessage(
        content="test",
        response_metadata={
            "headers": {
                "x-ratelimit-limit-tokens": "8000",
                "x-ratelimit-remaining-tokens": "1000",
                "x-ratelimit-reset-tokens": "31.5s",
            }
        },
    )
    await pacer.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
    assert pacer.next_request == 132

    response = httpx.Response(
        429,
        headers={"Retry-After": "1m3s"},
        request=httpx.Request("POST", "https://example.test"),
    )
    await pacer.on_llm_error(
        RateLimitError("Rate limited", response=response, body=None)
    )
    assert pacer.provider_errors == {429: 1}
    assert pacer.next_request == 160
