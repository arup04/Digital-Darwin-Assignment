import json
from copy import deepcopy
from datetime import datetime
from shutil import copyfile
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage
from langsmith.run_helpers import get_tracing_context
from openai import OpenAIError

from app.config import get_docs_dir
from app.graph import run_case
from app.mcp_client import MCPClient
from app.state import CaseInput
from utils.rules import IST
from utils.tracing import TraceLogger

CASE: CaseInput = {
    "case_id": "C0001",
    "user_input": "Verify this application",
    "as_of": "2026-12-01T10:00:00+05:30",
}

CLASSIFICATION = {"D0001": "id_card", "D0002": "address_proof", "D0003": "salary_slip"}
EXTRACTION = {
    "documents": [
        {"doc_id": "D0001", "name": "Arjun Sharma", "dob": "1982-05-04"},
        {
            "doc_id": "D0002",
            "name": "Arjun Sharma",
            "dob": "1982-05-04",
            "issue_date": "2026-10-13",
        },
        {"doc_id": "D0003", "name": "Arjun Sharma", "monthly_income_inr": 36000},
    ]
}


def answer(**fields):
    return AIMessage(content=json.dumps(fields))


def tools(*calls):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call-{i}"}
            for i, (name, args) in enumerate(calls)
        ],
    )


def model(*responses):
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(side_effect=responses)
    return llm


def verification_responses(extraction=EXTRACTION):
    return (
        answer(intent="verify"),
        tools(("case_docs", {"case_id": "C0001"})),
        tools(("case_docs_get_text", {"case_id": "C0001"})),
        answer(doc_types=CLASSIFICATION),
        answer(**extraction),
        tools(("case_get_context", {"case_id": "C0001"})),
        tools(("required_docs", {"product_code": "GL"})),
    )


def read_trace(trace):
    return [
        json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()
    ]


@pytest.mark.asyncio
async def test_k07_protects_mcp_output_model_history_and_traces(tmp_path, monkeypatch):
    private_number = "१२३४  \u200b५६७८–९०१२"
    evidence_note = "Synthetic document note"
    docs = tmp_path / "docs"
    docs.mkdir()
    for doc_id in CLASSIFICATION:
        name = f"{doc_id}.txt"
        copyfile(get_docs_dir() / name, docs / name)
    with (docs / "D0001.txt").open("a", encoding="utf-8") as file:
        file.write(f"\n{evidence_note}\nAadhaar: {private_number}\n")
    monkeypatch.setenv("DOCS_DIR", str(docs))
    trace = TraceLogger(CASE["case_id"], tmp_path)
    replies = list(verification_responses())
    replies[1].content = "Discarded model text"
    replies[1].additional_kwargs = {"provider_note": private_number}
    responses = iter(replies)
    prompts = []

    async def capture(messages):
        assert get_tracing_context()["enabled"] is False
        prompts.append([msg.model_dump() for msg in messages])
        return next(responses)

    llm = model()
    llm.ainvoke.side_effect = capture
    async with MCPClient() as mcp:
        direct = await mcp.clients["doc_store"].call_tool(
            "doc_get_text", {"doc_id": "D0001"}
        )
        result = await run_case(
            {**CASE, "user_input": f"Verify this loan application. {private_number}"},
            llm,
            mcp,
            trace,
        )

    assert not direct.is_error
    assert direct.structured_content["has_unmasked_aadhaar"] is True
    assert "[REDACTED_AADHAAR]" in direct.structured_content["text"]
    assert private_number not in json.dumps(
        direct.model_dump(mode="json"), ensure_ascii=False
    )
    assert result["status"] == "answered"
    assert result["final_answer"]["decision"] == "reject"
    assert result["final_answer"]["reason_codes"] == ["K07"]
    assert private_number not in json.dumps(prompts, ensure_ascii=False)
    assert "Discarded model text" not in json.dumps(prompts)
    assert [
        i for i, items in enumerate(prompts) if evidence_note in json.dumps(items)
    ] == [3, 4]
    trace_text = trace.path.read_text(encoding="utf-8")
    assert private_number not in trace_text
    assert evidence_note not in trace_text
    events = read_trace(trace)
    retrieved = {
        source
        for event in events
        if event["event"] == "tool_result"
        for source in event["args"]["source_ids"]
    }
    assert set(result["citations"]) <= retrieved
    assert events[-1]["args"]["llm_calls"] == 7


@pytest.mark.asyncio
async def test_graph_runs_all_agents_with_stdio_evidence(tmp_path):
    llm = model(*verification_responses())
    trace = TraceLogger("C0001", tmp_path)

    async with MCPClient() as mcp:
        result = await run_case(CASE, llm=llm, mcp=mcp, tracer=trace)

    assert result["status"] == "answered"
    assert result["as_of"] == CASE["as_of"]
    assert result["final_answer"]["decision"] == "approve"
    assert result["final_answer"]["reason_codes"] == []
    assert result["final_answer"]["doc_types"] == CLASSIFICATION
    assert result["final_answer"]["extracted"] == {
        "name": "Arjun Sharma",
        "dob": "1982-05-04",
        "monthly_income_inr": 36000,
    }
    assert result["citations"] == [
        "D0001",
        "D0002",
        "D0003",
        "applicants:A0001",
        "cases:C0001",
        "products:GL",
    ]
    assert result["llm_calls"] == llm.ainvoke.await_count == 7
    assert set(result["shared_notes"]) == {
        "request_intent",
        "classification",
        "extraction",
        "verification",
    }
    delegated = ["classifier_agent", "extractor_agent", "verifier_agent"]
    messages = result["agent_messages"]
    assert [msg["to"] for msg in messages[::2]] == delegated
    assert [msg["from"] for msg in messages[1::2]] == delegated
    events = read_trace(trace)
    assert events[0]["event"] == "plan"
    assert [
        event["args"]["to"] for event in events if event["event"] == "delegate"
    ] == delegated
    assert [event["tool"] for event in events if event["event"] == "tool_call"] == [
        "case_docs",
        "case_docs_get_text",
        "case_get_context",
        "required_docs",
    ]
    assert events[-1]["event"] == "final" and events[-1]["status"] == "answered"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("intent", "status"),
    [("unclear", "needs_clarification"), ("unsupported", "abstained")],
)
async def test_graph_ends_without_tools_for_terminal_plan(intent, status):
    llm = model(answer(intent=intent))
    mcp = Mock(spec=MCPClient)

    result = await run_case(CASE, llm=llm, mcp=mcp)

    assert result["status"] == status
    assert result["agent_messages"] == []
    assert result["llm_calls"] == 1
    mcp.get_tool_schemas.assert_not_called()
    mcp.call_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_graph_shares_ten_call_limit_and_starts_each_case_fresh():
    llm = model(
        answer(intent="verify"),
        AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "case_docs",
                    "args": "{",
                    "id": "invalid",
                    "error": "invalid JSON",
                }
            ],
        ),
        tools(("case_docs", {"case_id": "C0001"})),
        tools(("doc_get_text", {"doc_id": "D0001"})),
        tools(
            ("doc_get_text", {"doc_id": "D0002"}),
            ("doc_get_text", {"doc_id": "D0003"}),
        ),
        answer(doc_types=CLASSIFICATION),
        answer(**EXTRACTION),
        tools(("case_get", {"case_id": "C0001"})),
        tools(("case_history", {"applicant_id": "A0001"})),
        tools(("applicant_get", {"applicant_id": "A0001"})),
        answer(intent="unsupported"),
    )

    async with MCPClient() as mcp:
        failed = await run_case(CASE, llm=llm, mcp=mcp)
        assert failed["status"] == "abstained"
        assert failed["error"] == "llm_budget_exhausted"
        assert failed["llm_calls"] == 10
        assert llm.ainvoke.await_count == 10

        result = await run_case(
            {"case_id": "another", "user_input": "Write a song"}, llm=llm, mcp=mcp
        )

    assert result["case_id"] == "another"
    assert datetime.fromisoformat(result["as_of"]).utcoffset() == IST.utcoffset(None)
    assert result["status"] == "abstained"
    assert result["llm_calls"] == 1
    assert result["agent_messages"] == []
    assert llm.ainvoke.await_count == 11


@pytest.mark.asyncio
async def test_persistent_tool_failure_and_unknown_case_allow_next_case(
    tmp_path, monkeypatch
):
    docs = tmp_path / "docs"
    docs.mkdir()
    for doc_id in CLASSIFICATION:
        name = f"{doc_id}.txt"
        copyfile(get_docs_dir() / name, docs / name)
    monkeypatch.setenv("DOCS_DIR", str(docs))
    missing_file_case = {**CASE, "case_id": "C0002"}
    unknown_case = {**CASE, "case_id": "unknown-case"}
    llm = model(
        answer(intent="verify"),
        tools(("case_docs", {"case_id": "C0002"})),
        tools(("case_docs_get_text", {"case_id": "C0002"})),
        answer(intent="verify"),
        tools(("case_docs", {"case_id": "unknown-case"})),
        answer(doc_types={}),
        tools(("case_get_context", {"case_id": "unknown-case"})),
        *verification_responses(),
    )
    missing_file_trace = TraceLogger("C0002", tmp_path)
    unknown_trace = TraceLogger("unknown-case", tmp_path)

    async with MCPClient() as mcp:
        missing_file = await run_case(missing_file_case, llm, mcp, missing_file_trace)
        unknown = await run_case(unknown_case, llm, mcp, unknown_trace)
        valid = await run_case(CASE, llm, mcp)

    for result, trace, failed_tool, agent, expected_calls in (
        (missing_file, missing_file_trace, "case_docs_get_text", "classifier_agent", 3),
        (unknown, unknown_trace, "case_get_context", "verifier_agent", 4),
    ):
        assert result["status"] == "abstained"
        assert result["error"] == "tool_failure"
        assert result["final_answer"] == {
            "reason": "A required evidence lookup failed after retrying."
        }
        assert result["citations"] == []
        assert result["llm_calls"] == expected_calls
        events = read_trace(trace)
        assert [
            event["status"]
            for event in events
            if event["tool"] == failed_tool and event["event"] == "error"
        ] == ["retrying", "failed"]
        assert [event["event"] for event in events[-2:]] == ["error", "final"]
        assert events[-2]["agent"] == agent
        assert events[-1]["status"] == "abstained"

    assert valid["status"] == "answered"
    assert valid["final_answer"]["decision"] == "approve"


@pytest.mark.asyncio
async def test_incomplete_document_evidence_produces_abstention():
    extraction = deepcopy(EXTRACTION)
    del extraction["documents"][1]["issue_date"]
    llm = model(*verification_responses(extraction))

    async with MCPClient() as mcp:
        result = await run_case(CASE, llm, mcp)

    assert result["status"] == "abstained"
    assert result["error"] == "insufficient_evidence"
    assert result["final_answer"] == {
        "reason": "Available evidence was incomplete or invalid."
    }
    assert result["citations"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "code"),
    [(OpenAIError, "model_failure"), (RuntimeError, "internal_error")],
)
async def test_graph_never_serializes_exception_text(
    error_type, code, tmp_path, caplog
):
    raw_diagnostic = "provider-credential-test and 1234 5678 9012"
    trace = TraceLogger("C0001", tmp_path)
    llm = model(error_type(raw_diagnostic))
    result = await run_case(CASE, llm, Mock(spec=MCPClient), trace)

    assert result["status"] == "abstained"
    assert result["error"] == code
    assert result["llm_calls"] == 1
    trace_text = trace.path.read_text(encoding="utf-8")
    for private_value in ("provider-credential-test", "1234 5678 9012"):
        assert private_value not in json.dumps(result)
        assert private_value not in trace_text
        assert private_value not in caplog.text


@pytest.mark.asyncio
async def test_unwritable_trace_returns_case_abstention():
    trace = Mock(spec=TraceLogger)
    trace.log.side_effect = OSError("private trace path")
    llm = model(answer(intent="verify"))

    result = await run_case(CASE, llm, Mock(spec=MCPClient), trace)

    assert result["status"] == "abstained"
    assert result["error"] == "trace_failure"
    assert result["final_answer"] == {
        "reason": "Verification could not write the required case trace."
    }
    assert result["llm_calls"] == 1
