"""Tool abstraction layer — base Protocol, ToolResult, and ToolRegistry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass
class ToolResult:
    """Typed result from any tool call."""

    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None
    elapsed_ms: float = 0.0
    cached: bool = False

    @property
    def as_dict(self) -> dict[str, Any]:
        if not self.success:
            return {"error": self.error or "Tool call failed"}
        return self.data if isinstance(self.data, dict) else {"result": self.data}


@runtime_checkable
class Tool(Protocol):
    """Protocol every tool must satisfy."""

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str: ...

    @property
    def allowed_agents(self) -> frozenset[str]:
        """Agent class names that are allowed to call this tool."""
        ...

    def run(self, **kwargs: Any) -> ToolResult: ...


class BaseTool:
    """Mixin with timing and caching helpers for Tool implementations."""

    _name: str = ""
    _description: str = ""
    _allowed_agents: frozenset[str] = frozenset()

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def allowed_agents(self) -> frozenset[str]:
        return self._allowed_agents

    def _timed(self, fn: Callable[..., Any], **kwargs: Any) -> ToolResult:
        t0 = time.perf_counter()
        try:
            data = fn(**kwargs)
            elapsed = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                success=True,
                data=data,
                elapsed_ms=elapsed,
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            return ToolResult(
                tool_name=self.name,
                success=False,
                error=str(exc),
                elapsed_ms=elapsed,
            )

    def run(self, **kwargs: Any) -> ToolResult:  # pragma: no cover
        raise NotImplementedError


class ToolRegistry:
    """Central registry — agents query tools by name; access control enforced here."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def tools_for_agent(self, agent_class_name: str) -> list[Tool]:
        """Return all tools the given agent class is permitted to use."""
        return [t for t in self._tools.values() if agent_class_name in t.allowed_agents]

    def run(self, tool_name: str, agent_class_name: str, **kwargs: Any) -> ToolResult:
        """Run a tool with access control check."""
        tool = self._tools.get(tool_name)
        if tool is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )
        if agent_class_name not in tool.allowed_agents:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Agent '{agent_class_name}' is not authorised to call '{tool_name}'",
            )
        return tool.run(**kwargs)

    def all_names(self) -> list[str]:
        return list(self._tools.keys())
