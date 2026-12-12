import sys

import pytest
from mcp import Client, StdioServerParameters

from app.config import get_data_db, get_docs_dir


@pytest.mark.asyncio
async def test_kyc_server():

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "servers.kyc_rules"],
        env={
            "DATA_DB": str(get_data_db()),
            "DOCS_DIR": str(get_docs_dir()),
        },
    )

    async with Client(server) as client:

        # 1. Test tool discovery
        tools = await client.list_tools()

        names = {
            tool.name for tool in tools.tools
        }

        print("\nAvailable tools:", names)

        assert names == {
            "validate_id_format",
            "name_match_score",
            "required_docs",
            "evaluate_case",
        }

        # 2. Test name matching
        result = await client.call_tool(
            "name_match_score",
            {
                "name1": "Rahul Sharma",
                "name2": "Rahul Sharma",
            },
        )

        print("\n--- Name Match Score ---")
        print("Content:", result.content)
        print("Structured content:", result.structured_content)

        assert not result.is_error, "Name matching tool failed"

        assert result.structured_content is not None, (
            "name_match_score did not return structured content"
        )

        assert result.structured_content["score"] == 1.0
        assert result.structured_content["threshold"] == 0.85
        assert result.structured_content["matches"] is True

        # 3. Test required documents
        result = await client.call_tool(
            "required_docs",
            {"product_code": "PL"},
        )

        print("\n--- Required Documents ---")
        print("Content:", result.content)
        print("Structured content:", result.structured_content)

        assert not result.is_error, "Required documents tool failed"

        assert result.structured_content is not None, (
            "required_docs did not return structured content"
        )

        required = result.structured_content["result"]

        assert "id_card" in required
        assert "address_proof" in required
        assert "salary_slip" in required

        # 4. Test masked Aadhaar validation
        result = await client.call_tool(
            "validate_id_format",
            {"text": "Aadhaar: XXXX XXXX 4821"},
        )

        print("\n--- ID Format Validation ---")
        print("Content:", result.content)
        print("Structured content:", result.structured_content)

        assert not result.is_error, "ID validation tool failed"

        assert result.structured_content is not None, (
            "validate_id_format did not return structured content"
        )

        assert result.structured_content["valid_masked_format"] is True
        assert result.structured_content["has_masked_aadhaar"] is True
        assert result.structured_content["has_unmasked_aadhaar"] is False

        diagnostics = await client.call_tool(
            "name_match_score", {"name1": ["1234 5678 9012"], "name2": "Example"}
        )
        assert diagnostics.is_error
        assert diagnostics.content[0].text == "Tool request could not be completed"
