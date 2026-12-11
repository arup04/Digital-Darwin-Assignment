import asyncio
import sys
import time

from contextlib import AsyncExitStack
from typing import Any

from mcp import Client, StdioServerParameters

from app.config import BASE_DIR, get_data_db, get_docs_dir
from utils.tracing import TraceLogger, sanitize


class MCPToolError(Exception):
    """Raised when a tool fails after retrying."""


class MCPClient:

    SERVERS = {
        "doc_store": "servers.doc_store",
        "case_db": "servers.case_db",
        "kyc_rules": "servers.kyc_rules",
    }

    def __init__(self):

        self.clients = {}
        self.tools = {}
        self.stack = AsyncExitStack()

    async def __aenter__(self):

        await self.stack.__aenter__()

        try:

            for server_name, module in self.SERVERS.items():

                parameters = StdioServerParameters(
                    command=sys.executable,
                    args=["-m", module],
                    cwd=str(BASE_DIR),
                    env={
                        "DATA_DB": str(get_data_db()),
                        "DOCS_DIR": str(get_docs_dir()),
                    },
                )

                client = await self.stack.enter_async_context(
                    Client(parameters)
                )

                self.clients[server_name] = client

                result = await client.list_tools()

                for tool in result.tools:

                    if tool.name in self.tools:
                        raise ValueError(
                            f"Duplicate tool name: {tool.name}"
                        )

                    self.tools[tool.name] = {
                        "server": server_name,
                        "definition": tool,
                    }

            return self

        except BaseException:
            await self.stack.aclose()
            raise

    async def __aexit__(
        self,
        exc_type,
        exc_val,
        exc_tb,
    ):

        await self.stack.__aexit__(
            exc_type,
            exc_val,
            exc_tb,
        )

    def list_tools(self) -> list[str]:
        """Return all dynamically discovered tool names."""

        return sorted(self.tools)

    def get_tool_schemas(
        self,
        allowed_tools: list[str] | None = None,
    ) -> list[dict]:
        """Convert MCP definitions to LLM function schemas."""

        schemas = []

        for name, information in self.tools.items():

            if allowed_tools is not None:
                if name not in allowed_tools:
                    continue

            tool = information["definition"]

            definition = tool.model_dump(by_alias=True)

            parameters = definition.get(
                "inputSchema",
                definition.get("input_schema"),
            )

            if parameters is None:
                raise ValueError(
                    f"Missing input schema for {name}"
                )

            schemas.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description or "",
                    "parameters": parameters,
                },
            })

        return schemas

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict,
        agent: str = "system",
        tracer: TraceLogger | None = None,
    ) -> Any:
        """Execute a discovered tool with one retry."""

        if tool_name not in self.tools:
            raise MCPToolError("Unknown MCP tool")

        server_name = self.tools[tool_name]["server"]
        client = self.clients[server_name]

        for attempt in range(1, 3):

            start = time.perf_counter()

            if tracer:
                tracer.log(
                    agent=agent,
                    event="tool_call",
                    tool=tool_name,
                    args=arguments,
                    status="started",
                )

            try:

                result = await asyncio.wait_for(
                    client.call_tool(
                        tool_name,
                        arguments,
                    ),
                    timeout=30,
                )

                if result.is_error:
                    raise MCPToolError(
                        "MCP server returned an error"
                    )

                data = result.structured_content

                if data is None:
                    raise MCPToolError(
                        "Structured output unavailable"
                    )

                # Unwrap MCP list responses.
                if (
                    isinstance(data, dict)
                    and set(data) == {"result"}
                ):
                    data = data["result"]

                latency = (
                    time.perf_counter() - start
                ) * 1000

                if tracer:
                    tracer.log(
                        agent=agent,
                        event="tool_result",
                        tool=tool_name,
                        args={"attempt": attempt},
                        status="success",
                        latency_ms=latency,
                    )

                return sanitize(data)

            except Exception:

                latency = (
                    time.perf_counter() - start
                ) * 1000

                if tracer:
                    tracer.log(
                        agent=agent,
                        event="error",
                        tool=tool_name,
                        args={"attempt": attempt},
                        status="retrying" if attempt == 1
                        else "failed",
                        latency_ms=latency,
                    )

                if attempt == 1:
                    await asyncio.sleep(0.5)

        raise MCPToolError(
            "Tool execution failed after two attempts"
        ) from None