"""Connect agents to the data MCP server and expose its tools in OpenAI function-calling format."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from mcp import Client, StdioServerParameters

from .config import Settings


class Toolbox:
    def __init__(self, client: Client, tools: list):
        self.client = client
        self.tools = tools

    def openai_tools(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t.name, "description": t.description or "", "parameters": t.input_schema}}
            for t in self.tools]

    def read_only(self) -> bool:
        """Every tool the server offers declares itself read-only."""
        return all(t.annotations is not None and t.annotations.read_only_hint for t in self.tools)

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.client.call_tool(name, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        try:
            data = json.loads(text) if text else {}
        except json.JSONDecodeError:
            data = {"text": text}
        if result.is_error:
            return {"error": text or "tool error"}
        return data


@asynccontextmanager
async def connect(settings: Settings) -> AsyncIterator[Toolbox]:
    if settings.mcp_transport == "inprocess":
        from .data_server import build_server

        target = build_server(settings.tables_dir)
    else:  # a separate process speaking MCP over stdin/stdout, as a real deployment would
        env = dict(os.environ, SMARTOPS_TABLES=str(settings.tables_dir),
                   PYTHONPATH=os.pathsep.join([str(Path(__file__).resolve().parents[1]),
                                               os.environ.get("PYTHONPATH", "")]))
        target = StdioServerParameters(command=sys.executable, args=["-m", "smartops.data_server"], env=env)
    async with Client(target) as client:
        listed = await client.list_tools()
        yield Toolbox(client, listed.tools)
