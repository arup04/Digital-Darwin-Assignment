import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from agents.classifier import classifier_agent
from agents.common import AgentError
from app.llm import LLMBudget


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "t"}])


@pytest.mark.asyncio
async def test_permissions_follow_discovered_evidence():
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(side_effect=[
        call("case_docs", case_id="loan"),
        call("case_docs_get_text", case_id="loan"),
        AIMessage(content='{"doc_types":{"opaque":"other"}}'),
    ])
    mcp = Mock()
    mcp.call_tool = AsyncMock(side_effect=[
        ["opaque"], [{"doc_id": "opaque", "text": "memo", "has_unmasked_aadhaar": False}],
    ])
    result = await classifier_agent({"case_id": "loan"}, llm, mcp, LLMBudget())
    permissions = [c.kwargs["allowed_tools"] for c in mcp.get_tool_schemas.call_args_list]
    assert permissions == [["case_docs"], ["doc_get_text", "case_docs_get_text"]]
    prompts = [call.args[0] for call in llm.ainvoke.await_args_list]
    assert all(
        [message.type for message in prompt] == ["system", "human"]
        for prompt in prompts
    )
    assert json.loads(prompts[1][-1].content)["document_ids"] == ["opaque"]
    assert json.loads(prompts[2][-1].content)["documents"] == {"opaque": "memo"}
    assert result["citations"] == ["opaque"]
    assert result["llm_calls"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", [
    call("doc_get_text"),
    call("doc_get_text", doc_id="foreign"),
    call("case_docs_get_text", case_id="foreign"),
])
async def test_invalid_reads_never_reach_server(selection):
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(side_effect=[call("case_docs", case_id="loan"), selection])
    mcp = Mock()
    mcp.call_tool = AsyncMock(return_value=["owned"])
    with pytest.raises(AgentError):
        await classifier_agent({"case_id": "loan"}, llm, mcp, LLMBudget())
    assert mcp.call_tool.await_count == 1
