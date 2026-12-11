import json

import pytest

from app.mcp_client import MCPClient, MCPToolError
from utils.tracing import TraceLogger


@pytest.mark.asyncio
async def test_discover_all_tools():

    async with MCPClient() as client:

        tools = client.list_tools()

        print("\nDiscovered tools:", tools)

        assert len(tools) == 12

        assert "case_docs" in tools
        assert "case_get" in tools
        assert "evaluate_case" in tools


@pytest.mark.asyncio
async def test_tool_schemas():

    async with MCPClient() as client:

        schemas = client.get_tool_schemas()

        assert len(schemas) == 12

        for schema in schemas:

            assert schema["type"] == "function"
            assert "name" in schema["function"]
            assert "parameters" in schema["function"]

        filtered = client.get_tool_schemas(
            allowed_tools=["case_docs", "doc_get_text"]
        )

        assert len(filtered) == 2

        print("\nFiltered schemas:", filtered)


@pytest.mark.asyncio
async def test_dynamic_tool_routing():

    async with MCPClient() as client:

        docs = await client.call_tool(
            "case_docs",
            {"case_id": "C0001"},
        )

        assert docs == [
            "D0001",
            "D0002",
            "D0003",
        ]

        case = await client.call_tool(
            "case_get",
            {"case_id": "C0001"},
        )

        assert case["case_id"] == "C0001"

        score = await client.call_tool(
            "name_match_score",
            {
                "name1": "Rahul Sharma",
                "name2": "Rahul Sharma",
            },
        )

        assert score["score"] == 1.0

        print("\nDynamic routing successful")


@pytest.mark.asyncio
async def test_unknown_tool():

    async with MCPClient() as client:

        with pytest.raises(MCPToolError):

            await client.call_tool(
                "nonexistent_tool",
                {},
            )


@pytest.mark.asyncio
async def test_retry_and_trace(tmp_path):

    tracer = TraceLogger(
        case_id="TEST001",
        output_dir=tmp_path,
    )

    async with MCPClient() as client:

        with pytest.raises(MCPToolError):

            await client.call_tool(
                "case_get",
                {"case_id": "NON_EXISTENT"},
                agent="verifier_agent",
                tracer=tracer,
            )

    entries = [
        json.loads(line)
        for line in tracer.path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    calls = [
        entry for entry in entries
        if entry["event"] == "tool_call"
    ]

    errors = [
        entry for entry in entries
        if entry["event"] == "error"
    ]

    assert len(calls) == 2
    assert len(errors) == 2

    assert errors[0]["status"] == "retrying"
    assert errors[1]["status"] == "failed"
