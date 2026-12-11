import json

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agents.common import tool_request
from app.llm import LLMBudget, get_llm
from app.mcp_client import MCPClient
from scripts.smoke import run_smoke
from utils.security import sanitize


async def main():

    llm = get_llm()
    budget = LLMBudget()

    async with MCPClient() as mcp:

        allowed_tools = [
            "product_get",
            "required_docs",
            "name_match_score",
        ]

        schemas = mcp.get_tool_schemas(
            allowed_tools=allowed_tools
        )

        llm_with_tools = llm.bind_tools(schemas)

        messages = [
            SystemMessage(
                content=(
                    "You are a loan verification assistant. "
                    "Use available tools to retrieve factual "
                    "information. Do not invent loan policies."
                )
            ),
            HumanMessage(
                content=(
                    "What documents are required for "
                    "a personal loan with product code PL?"
                )
            ),
        ]

        response = await budget.invoke(
            llm_with_tools,
            messages,
        )

        print("\nLLM selected tools:")
        print(sanitize(response.tool_calls))

        if not response.tool_calls:

            raise RuntimeError(
                "The model did not select any tools"
            )

        messages.append(tool_request(response.tool_calls))

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]
            arguments = tool_call["args"]

            if tool_name not in allowed_tools or arguments != sanitize(arguments):

                raise RuntimeError(
                    "Model selected an unauthorized tool"
                )

            print("\nSelected tool:", tool_name)
            print("Arguments:", arguments)

            result = await mcp.call_tool(
                tool_name,
                arguments,
                agent="test_agent",
            )

            print("MCP result:", result)

            messages.append(
                ToolMessage(
                    content=json.dumps(
                        result,
                        ensure_ascii=False,
                    ),
                    tool_call_id=tool_call["id"],
                )
            )

        final_response = await budget.invoke(
            llm,
            messages,
        )

        print("\nFinal answer:")
        print(sanitize(final_response.content))

        print("\nTotal LLM calls:", budget.calls)
        print("Remaining budget:", budget.remaining)


if __name__ == "__main__":
    run_smoke(main)
