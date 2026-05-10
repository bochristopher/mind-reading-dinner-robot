"""Native Anthropic tool-use agent (Intel-Mac branch — no rfx).

Mirrors the shape of `rfx.Agent` so swapping branches later is mechanical:

    skills = build_skills(robot)
    agent = MindReadingAgent(skills=skills, model="claude-sonnet-4-...")
    agent.execute("the spicy one")     # ask -> tools -> robot acts -> report

The agent knows nothing about robotics — it only knows how to map a
docstring-typed Python function to an Anthropic tool spec, run a tool-use
loop, and return the assistant's final text.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.environ.get("RFX_AGENT_MODEL", "claude-sonnet-4-20250514")
DEFAULT_SYSTEM_PROMPT = """You are the brain of a tabletop dinner-picking robot.

You have a fixed Orbbec Gemini 2 RGB-D camera looking down at the workspace
and a 6-DOF reBot arm with a gripper. The user types short, ambiguous hints
like "the spicy one" or "what I'd put on toast". Your job:

  1. Call look_at_table to capture a fresh frame.
  2. Call find_object(hint) with the user's hint to ground it to a 3D point.
  3. Call pick_at_last_target to execute the pick.
  4. Optionally call gripper("open") to release.

Be terse. Report what you saw and what you did in 1-2 sentences. If a skill
fails or refuses, say so plainly — never lie about success.
"""


# ---------------------------------------------------------------------------
# Docstring -> tool spec
# ---------------------------------------------------------------------------

_DOC_ARG_RE = re.compile(r"^\s+(\w+):\s*(.+?)\s*$")


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (description, {param_name: param_doc}). Google-style."""
    if not doc:
        return "", {}
    desc_lines: list[str] = []
    params: dict[str, str] = {}
    in_args = False
    for line in doc.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("args:"):
            in_args = True
            continue
        if in_args:
            if not line.strip():
                in_args = False
                continue
            m = _DOC_ARG_RE.match(line)
            if m:
                params[m.group(1)] = m.group(2)
        else:
            desc_lines.append(stripped)
    return " ".join(s for s in desc_lines if s).strip(), params


_TYPE_MAP = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _python_type_to_json_schema(t: Any) -> dict[str, Any]:
    if t in _TYPE_MAP:
        return {"type": _TYPE_MAP[t]}
    return {"type": "string"}  # fallback


def callable_to_tool_spec(fn: Callable[..., Any]) -> dict[str, Any]:
    """Convert a docstring-typed Python function to an Anthropic tool spec."""
    description, param_docs = _parse_docstring(fn.__doc__ or "")
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)

    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        ptype = hints.get(name, str)
        prop = _python_type_to_json_schema(ptype)
        if name in param_docs:
            prop["description"] = param_docs[name]
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "name": fn.__name__,
        "description": description or fn.__name__,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_tokens: int = 1024
    max_tool_calls: int = 10
    api_key: str | None = None
    verbose: bool = False
    tool_call_log: list[dict[str, Any]] = field(default_factory=list)


class MindReadingAgent:
    """Anthropic tool-use loop bound to a list of Python skill callables."""

    def __init__(
        self,
        skills: list[Callable[..., Any]],
        *,
        model: str = DEFAULT_MODEL,
        config: AgentConfig | None = None,
    ) -> None:
        self.config = config or AgentConfig(model=model)
        self.skills = {fn.__name__: fn for fn in skills}
        self.tools = [callable_to_tool_spec(fn) for fn in skills]
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as err:
            raise ImportError(
                "anthropic package required: `pip install anthropic`."
            ) from err
        self._client = anthropic.Anthropic(api_key=self.config.api_key)

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        fn = self.skills.get(name)
        if fn is None:
            return f"Unknown skill: {name}", True
        try:
            result = fn(**arguments)
            return str(result) if result is not None else "ok", False
        except Exception as exc:  # noqa: BLE001
            logger.exception("Skill %s raised", name)
            return f"{type(exc).__name__}: {exc}", True

    def execute(self, command: str) -> str:
        """Run the LLM tool-use loop until the model returns plain text."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": command}]
        calls = 0
        last_text: str | None = None

        while calls < self.config.max_tool_calls:
            response = self._client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                system=self.config.system_prompt,
                tools=self.tools,
                messages=messages,
            )

            tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            text_blocks = [b.text for b in response.content if getattr(b, "type", None) == "text"]
            last_text = "\n".join(text_blocks).strip() or last_text

            if not tool_uses:
                return last_text or "Done."

            messages.append({"role": "assistant", "content": response.content})
            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                args = tu.input or {}
                if self.config.verbose:
                    print(f"[agent] call {tu.name}({json.dumps(args)})")
                result, is_err = self._call_tool(tu.name, args)
                self.config.tool_call_log.append(
                    {"name": tu.name, "args": args, "result": result, "error": is_err}
                )
                if self.config.verbose:
                    print(f"[agent]   -> {result}")
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": result,
                    "is_error": is_err,
                })
                calls += 1

            messages.append({"role": "user", "content": tool_results})

        return last_text or "Reached max tool calls without final answer."
