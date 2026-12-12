import sys

import pytest
from mcp import Client, StdioServerParameters

from app.config import get_data_db, get_docs_dir


@pytest.mark.asyncio
async def test_doc_store():

    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "servers.doc_store"],
        env={
            "DATA_DB": str(get_data_db()),
            "DOCS_DIR": str(get_docs_dir()),
        },
    )

    async with Client(server) as client:

        result = await client.list_tools()

        tool_names = {
            tool.name for tool in result.tools
        }

        assert tool_names == {
            "case_docs",
            "doc_get_text",
            "case_docs_get_text",
            "product_get",
        }

        docs = await client.call_tool(
            "case_docs",
            {"case_id": "C0001"},
        )

        assert not docs.is_error

        print("\nCase documents:")
        print(docs.structured_content)

        document = await client.call_tool(
            "doc_get_text",
            {"doc_id": "D0001"},
        )

        assert not document.is_error

        print("\nDocument:")
        print(document.structured_content)

        product = await client.call_tool(
            "product_get",
            {"product_code": "PL"},
        )

        assert not product.is_error

        print("\nProduct:")
        print(product.structured_content)
