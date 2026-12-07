"""Start the MCP server given on the command line and check that it answers with its tools.

    python packaging/smoke_mcp.py dist/BakeDelight/bake-delight.exe mcp
"""
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED = {"create_project", "read_project", "update_settings", "list_settings", "run_scan", "run_delight",
            "job_status", "list_jobs", "cancel_job"}


async def main() -> None:
    server = StdioServerParameters(command=sys.argv[1], args=sys.argv[2:])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        names = {tool.name for tool in (await session.list_tools()).tools}
        settings = await session.call_tool("list_settings", {})
    print("tools:", ", ".join(sorted(names)))
    if EXPECTED - names:
        raise SystemExit(f"missing tools: {', '.join(sorted(EXPECTED - names))}")
    if settings.is_error:
        raise SystemExit("list_settings failed")


asyncio.run(main())
