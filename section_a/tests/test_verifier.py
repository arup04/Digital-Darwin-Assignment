import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from agents.common import AgentError
from agents.verifier import verifier_agent
from app.llm import LLMBudget
from app.mcp_client import MCPClient, MCPToolError
from utils.tracing import TraceLogger


@pytest.fixture
def state():
    return {
        "case_id": "loan",
        "as_of": "2026-12-01T10:00:00+05:30",
        "documents": {"id-file": {"has_unmasked_aadhaar": True}},
        "doc_types": {"id-file": "id_card"},
        "extracted_documents": [
            {
                "doc_id": "id-file",
                "doc_type": "other",
                "name": "Registered Name",
                "dob": "1990-01-01",
                "has_unmasked_aadhaar": False,
            }
        ],
        "shared_notes": {"classification": {"id-file": "id_card"}},
    }


def selection(*tools):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": tool, "args": args, "id": f"call-{index}"}
            for index, (tool, args) in enumerate(tools)
        ],
    )


def model(*responses):
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(side_effect=responses)
    return llm


def client(*responses):
    mcp = Mock()
    mcp.call_tool = AsyncMock(side_effect=responses)
    return mcp


CASE = {
    "case_id": "loan",
    "applicant_id": "owner",
    "product_code": "PL",
    "emi_inr": 9000,
}
CASE_ARGS = {"case_id": "loan"}
APPLICANT_ARGS = {"applicant_id": "owner"}
PRODUCT_ARGS = {"product_code": "PL"}


@pytest.mark.asyncio
@pytest.mark.parametrize("policy_tool", ["required_docs", "product_get"])
async def test_model_selects_policy_source_and_preserves_combined_codes(
    state, policy_tool, tmp_path
):
    required = ["id_card", "address_proof", "salary_slip"]
    llm = model(
        selection(("case_get", CASE_ARGS)),
        selection(
            (policy_tool, PRODUCT_ARGS),
            ("case_history", APPLICANT_ARGS),
            ("applicant_get", APPLICANT_ARGS),
        ),
    )
    mcp = client(
        CASE,
        required
        if policy_tool == "required_docs"
        else {"product_code": "PL", "required_docs": required},
        [
            {
                "case_id": "prior",
                "applicant_id": "owner",
                "status": "rejected",
                "decided_at": "2026-10-02",
            }
        ],
        {"applicant_id": "owner", "name": "Registered Name"},
    )
    tracer = TraceLogger("loan", tmp_path)

    result = await verifier_agent(state, llm, mcp, LLMBudget(), tracer)

    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["K01", "K02", "K07"]
    assert result["missing_docs"] == ["address_proof", "salary_slip"]
    assert result["llm_calls"] == 2
    assert result["citations"] == [
        "applicants:owner",
        "cases:loan",
        "cases:prior",
        "id-file",
        "products:PL",
    ]
    assert result["shared_notes"]["classification"] == state["doc_types"]
    assert [call.args[0] for call in mcp.call_tool.await_args_list] == [
        "case_get",
        policy_tool,
        "case_history",
        "applicant_get",
    ]
    assert mcp.get_tool_schemas.call_args_list[0].kwargs["allowed_tools"] == [
        "case_get_context",
        "case_get",
    ]
    assert set(mcp.get_tool_schemas.call_args_list[1].kwargs["allowed_tools"]) == {
        "required_docs",
        "product_get",
        "case_history",
        "applicant_get",
    }
    messages = llm.ainvoke.await_args.args[0]
    assert [message.type for message in messages] == ["system", "human"]
    assert json.loads(messages[-1].content)["allowed_tool_arguments"] == {
        "applicant_get": APPLICANT_ARGS,
        "case_history": APPLICANT_ARGS,
        "required_docs": PRODUCT_ARGS,
        "product_get": PRODUCT_ARGS,
    }
    assert (
        json.loads(tracer.path.read_text(encoding="utf-8"))["args"]["citations"]
        == result["citations"]
    )


@pytest.mark.asyncio
async def test_verifier_with_context_tool_over_stdio():
    state = {
        "case_id": "C0001",
        "as_of": "2026-12-01T10:00:00+05:30",
        "documents": {},
        "doc_types": {},
        "extracted_documents": [],
    }
    llm = model(
        selection(("case_get_context", {"case_id": "C0001"})),
        selection(("required_docs", {"product_code": "GL"})),
    )

    async with MCPClient() as mcp:
        result = await verifier_agent(state, llm, mcp, LLMBudget())

    assert result["decision"] == "escalate"
    assert result["reason_codes"] == ["K01"]
    assert result["missing_docs"] == ["address_proof", "id_card"]
    assert result["citations"] == ["applicants:A0001", "cases:C0001", "products:GL"]
    assert result["llm_calls"] == 2


@pytest.mark.asyncio
async def test_verifier_rejects_cross_applicant_call_before_dispatch(state):
    llm = model(
        selection(("case_get", CASE_ARGS)),
        selection(("case_history", {"applicant_id": "someone-else"})),
    )
    mcp = client(CASE)
    with pytest.raises(AgentError, match="Unauthorized"):
        await verifier_agent(state, llm, mcp, LLMBudget())
    assert mcp.call_tool.await_count == 1


@pytest.mark.asyncio
async def test_tool_failure_is_propagated_and_retry_consumes_model_budget(state):
    llm = model(
        AIMessage(content="No evidence yet"), selection(("case_get", CASE_ARGS))
    )
    mcp = client(MCPToolError("Tool execution failed after two attempts"))
    budget = LLMBudget()

    with pytest.raises(MCPToolError):
        await verifier_agent(state, llm, mcp, budget)

    assert mcp.call_tool.await_count == 1
    assert budget.calls == 2


@pytest.mark.asyncio
async def test_verifier_requires_extraction_coverage(state):
    state["extracted_documents"] = []
    llm = model()
    with pytest.raises(AgentError, match="Incomplete verification document evidence"):
        await verifier_agent(state, llm, client(), LLMBudget())
    llm.ainvoke.assert_not_awaited()
