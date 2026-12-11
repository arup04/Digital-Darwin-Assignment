import json
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app.graph import run_case
from app.llm import LLMCallLimitError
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


@pytest.mark.asyncio
async def test_graph_runs_all_agents_with_stdio_evidence(tmp_path):
    llm = model(
        answer(intent="verify"),
        tools(("case_docs", {"case_id": "C0001"})),
        tools(("case_docs_get_text", {"case_id": "C0001"})),
        answer(doc_types=CLASSIFICATION),
        answer(**EXTRACTION),
        tools(("case_get_context", {"case_id": "C0001"})),
        tools(("required_docs", {"product_code": "GL"})),
    )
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
    events = [
        json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()
    ]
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
        with pytest.raises(LLMCallLimitError):
            await run_case(CASE, llm=llm, mcp=mcp)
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
