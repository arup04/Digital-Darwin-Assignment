import sys

import pytest
from mcp import Client, StdioServerParameters

from app.config import get_data_db, get_docs_dir


@pytest.fixture
def server():
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "servers.case_db"],
        env={
            "DATA_DB": str(get_data_db()),
            "DOCS_DIR": str(get_docs_dir()),
        },
    )


@pytest.mark.asyncio
async def test_tool_discovery(server):

    async with Client(server) as client:

        result = await client.list_tools()

        names = {tool.name for tool in result.tools}

        assert names == {
            "applicant_get",
            "case_get",
            "case_get_context",
            "case_history",
        }


@pytest.mark.asyncio
async def test_case_get(server):

    async with Client(server) as client:

        result = await client.call_tool(
            "case_get",
            {"case_id": "C0001"},
        )

        assert not result.is_error

        case = result.structured_content

        assert case["case_id"] == "C0001"
        assert case["applicant_id"] == "A0001"
        assert case["status"] == "open"
        assert case["emi_inr"] > 0
        assert isinstance(case["reason_codes"], list)

        print("\nCase:", case)


@pytest.mark.asyncio
async def test_applicant_get(server):

    async with Client(server) as client:

        result = await client.call_tool(
            "applicant_get",
            {"applicant_id": "A0001"},
        )

        assert not result.is_error

        applicant = result.structured_content

        assert applicant["applicant_id"] == "A0001"
        assert applicant["name"]
        assert applicant["dob"]

        print("\nApplicant:", applicant)


@pytest.mark.asyncio
async def test_case_history(server):

    async with Client(server) as client:

        result = await client.call_tool(
            "case_history",
            {"applicant_id": "A0001"},
        )

        assert not result.is_error

        history = result.structured_content["result"]

        assert len(history) >= 1

        assert all(
            case["applicant_id"] == "A0001"
            for case in history
        )

        assert any(
            case["case_id"] == "C0001"
            for case in history
        )

        print("\nHistory:", history)


@pytest.mark.asyncio
async def test_unknown_case(server):

    async with Client(server) as client:

        result = await client.call_tool(
            "case_get",
            {"case_id": "NON_EXISTENT"},
        )

        assert result.is_error
