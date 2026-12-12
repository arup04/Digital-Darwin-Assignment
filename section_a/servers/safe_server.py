from typing import Any

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, InputRequiredResult


class SafeMCPServer(MCPServer):
    """Keep SDK validation details and tool exceptions out of stdio responses."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        try:
            return await super().call_tool(name, arguments, context)
        except Exception:  # noqa: BLE001 - Do not emit raw SDK or tool diagnostics.
            raise ToolError("Tool request could not be completed") from None
