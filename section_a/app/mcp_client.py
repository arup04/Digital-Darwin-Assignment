import asyncio
import sys
import time
from contextlib import AsyncExitStack
from typing import Any, ClassVar

from mcp import Client, StdioServerParameters

from app.config import BASE_DIR, get_data_db, get_docs_dir
from utils.security import sanitize
from utils.tracing import TraceLogger


class MCPToolError(Exception):
    """Raised when a tool fails after retrying."""


_SOURCE_FIELDS = {
    "doc_get_text": ("doc_id", ""),
    "case_docs_get_text": ("doc_id", ""),
    "case_get": ("case_id", "cases:"),
    "case_history": ("case_id", "cases:"),
    "applicant_get": ("applicant_id", "applicants:"),
    "product_get": ("product_code", "products:"),
}


def _source_ids(tool: str, arguments: dict, result: Any) -> list[str]:
    if tool == "case_get_context" and isinstance(result, dict):
        return sorted(
            {
                *_source_ids("case_get", {}, result.get("case")),
                *_source_ids("applicant_get", {}, result.get("applicant")),
                *_source_ids("case_history", {}, result.get("history")),
            }
        )
    if tool == "required_docs" and isinstance(result, list):
        return _source_ids("product_get", {}, arguments)
    if tool not in _SOURCE_FIELDS:
        return []
    key, prefix = _SOURCE_FIELDS[tool]
    records = result if isinstance(result, list) else [result]
    return sorted(
        {
            prefix + row[key]
            for row in records
            if isinstance(row, dict) and isinstance(row.get(key), str)
        }
    )


class MCPClient:
    SERVERS: ClassVar[dict[str, str]] = {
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

                client = await self.stack.enter_async_context(Client(parameters))

                self.clients[server_name] = client

                result = await client.list_tools()

                for tool in result.tools:
                    if tool.name in self.tools:
                        raise ValueError(f"Duplicate tool name: {tool.name}")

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
            if allowed_tools is not None and name not in allowed_tools:
                continue

            tool = information["definition"]

            definition = tool.model_dump(by_alias=True)

            parameters = definition.get(
                "inputSchema",
                definition.get("input_schema"),
            )

            if parameters is None:
                raise ValueError(f"Missing input schema for {name}")

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": tool.description or "",
                        "parameters": parameters,
                    },
                }
            )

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
                    args={**arguments, "attempt": attempt},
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
                    raise MCPToolError("MCP server returned an error")

                data = result.structured_content

                if data is None:
                    raise MCPToolError("Structured output unavailable")

                # Unwrap MCP list responses.
                if isinstance(data, dict) and set(data) == {"result"}:
                    data = data["result"]

            except Exception:  # noqa: BLE001 - MCP failures share one bounded retry.
                latency = (time.perf_counter() - start) * 1000

                if tracer:
                    tracer.log(
                        agent=agent,
                        event="error",
                        tool=tool_name,
                        args={"attempt": attempt},
                        status="retrying" if attempt == 1 else "failed",
                        latency_ms=latency,
                    )

                if attempt == 1:
                    await asyncio.sleep(0.5)
                continue

            data = sanitize(data)
            if tracer:
                trace_args = {
                    "attempt": attempt,
                    "source_ids": _source_ids(tool_name, arguments, data),
                }
                if tool_name == "case_docs" and isinstance(data, list):
                    trace_args["document_ids"] = data
                tracer.log(
                    agent=agent,
                    event="tool_result",
                    tool=tool_name,
                    args=trace_args,
                    status="success",
                    latency_ms=(time.perf_counter() - start) * 1000,
                )
            return data

        raise MCPToolError("Tool execution failed after two attempts") from None
