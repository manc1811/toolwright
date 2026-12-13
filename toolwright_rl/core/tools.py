"""Tool registry and the strict tool-call parser.

The registry is the single source of truth for three things that must never drift
apart: the tool docs rendered into the system prompt, what the parser accepts, and
what the environment dispatches.

The parser is strict by design. A malformed call is reported back to the model as an
error observation; it is never repaired, guessed at, or partially accepted. Parser
leniency is a reward-hacking surface, so every accepted form is an explicit rule here.

Accepted form, exactly:

* the reply contains exactly one fenced code block (free text around it is allowed);
* both fence markers sit on their own line, starting at column 0;
* the opening marker is either bare or tagged ``json``; the closing marker is bare;
* the block body is one JSON object with exactly the keys ``tool`` and ``args``;
* ``tool`` names a registered tool and ``args`` is an object holding exactly that
  tool's parameters (required ones present, no unknown ones), each a JSON string.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

MAX_ACTION_CHARS = 8000
"""Replies longer than this are rejected outright (resource guard)."""


@dataclass(frozen=True)
class ToolParam:
    name: str
    description: str
    required: bool = True


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: tuple[ToolParam, ...] = ()
    terminal: bool = False


INSPECT_SCHEMA = ToolSpec(
    name="inspect_schema",
    description=(
        "Look at the database structure. Without `table`, lists the tables. "
        "With `table`, shows that table's CREATE TABLE statement."
    ),
    params=(ToolParam("table", "Name of one table.", required=False),),
)

EXECUTE_SQL = ToolSpec(
    name="execute_sql",
    description=(
        "Run one read-only SQLite query and see its result rows. "
        "Only a single SELECT or WITH statement is allowed."
    ),
    params=(ToolParam("query", "The SQL statement to run."),),
)

FINAL_ANSWER = ToolSpec(
    name="final_answer",
    description=(
        "Submit your answer and end the episode. The answer is the SQL query whose "
        "result answers the question, or, when the answer is a single value, that value."
    ),
    params=(ToolParam("answer", "A SQL query, or a single value written as text."),),
    terminal=True,
)

TOOLS: tuple[ToolSpec, ...] = (INSPECT_SCHEMA, EXECUTE_SQL, FINAL_ANSWER)
TOOL_REGISTRY: dict[str, ToolSpec] = {tool.name: tool for tool in TOOLS}


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {"tool": self.tool, "args": dict(self.args)}


class ParseErrorCode(StrEnum):
    TOO_LONG = "too_long"
    NO_BLOCK = "no_block"
    MALFORMED_FENCE = "malformed_fence"
    UNCLOSED_BLOCK = "unclosed_block"
    MULTIPLE_BLOCKS = "multiple_blocks"
    BAD_FENCE_TAG = "bad_fence_tag"
    INVALID_JSON = "invalid_json"
    DUPLICATE_KEY = "duplicate_key"
    NOT_AN_OBJECT = "not_an_object"
    BAD_TOP_LEVEL_KEYS = "bad_top_level_keys"
    UNKNOWN_TOOL = "unknown_tool"
    ARGS_NOT_OBJECT = "args_not_object"
    MISSING_ARG = "missing_arg"
    UNKNOWN_ARG = "unknown_arg"
    BAD_ARG_TYPE = "bad_arg_type"


class ToolCallParseError(Exception):
    """A reply that does not contain a well-formed tool call.

    ``message`` is shown to the model, so it may only ever describe the model's own
    reply.
    """

    def __init__(self, code: ParseErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


_FENCE_LINE = re.compile(r"^```([^\s`]*)[ \t]*$")
_ALLOWED_OPEN_TAGS = frozenset({"", "json"})


class _DuplicateKey(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _DuplicateKey(key)
        seen[key] = value
    return seen


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def _extract_block(text: str) -> str:
    lines = text.split("\n")
    fences: list[tuple[int, str]] = []
    for index, raw in enumerate(lines):
        if "```" not in raw:
            continue
        match = _FENCE_LINE.match(raw.rstrip("\r"))
        if match is None:
            raise ToolCallParseError(
                ParseErrorCode.MALFORMED_FENCE,
                "Each ``` marker must be on its own line, starting at the first column.",
            )
        fences.append((index, match.group(1)))

    if not fences:
        raise ToolCallParseError(
            ParseErrorCode.NO_BLOCK,
            "No tool call found. Reply with one JSON tool call inside a ``` fenced block.",
        )
    if len(fences) == 1:
        raise ToolCallParseError(
            ParseErrorCode.UNCLOSED_BLOCK,
            "The fenced block is not closed. End it with a line containing only ```.",
        )
    if len(fences) > 2:
        raise ToolCallParseError(
            ParseErrorCode.MULTIPLE_BLOCKS,
            "More than one fenced block found. Reply with exactly one tool call per turn.",
        )

    (open_index, open_tag), (close_index, close_tag) = fences
    if open_tag not in _ALLOWED_OPEN_TAGS or close_tag != "":
        raise ToolCallParseError(
            ParseErrorCode.BAD_FENCE_TAG,
            "The fenced block must open with ```json (or ```) and close with ```.",
        )
    return "\n".join(line.rstrip("\r") for line in lines[open_index + 1 : close_index])


def _load_json(body: str) -> Any:
    try:
        return json.loads(
            body,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except _DuplicateKey as exc:
        raise ToolCallParseError(
            ParseErrorCode.DUPLICATE_KEY,
            f"The JSON object repeats the key {exc.args[0]!r}. Use each key once.",
        ) from None
    except json.JSONDecodeError as exc:
        raise ToolCallParseError(
            ParseErrorCode.INVALID_JSON,
            f"The fenced block is not valid JSON ({exc.msg}, line {exc.lineno} "
            f"column {exc.colno}).",
        ) from None
    except (ValueError, RecursionError):
        raise ToolCallParseError(
            ParseErrorCode.INVALID_JSON,
            "The fenced block is not valid JSON.",
        ) from None


def parse_tool_call(text: str) -> ToolCall:
    """Parse a model reply into a tool call, or raise :class:`ToolCallParseError`."""
    if len(text) > MAX_ACTION_CHARS:
        raise ToolCallParseError(
            ParseErrorCode.TOO_LONG,
            f"The reply is too long (limit {MAX_ACTION_CHARS} characters).",
        )

    payload = _load_json(_extract_block(text))

    if not isinstance(payload, dict):
        raise ToolCallParseError(
            ParseErrorCode.NOT_AN_OBJECT,
            'The tool call must be a JSON object like {"tool": "...", "args": {...}}.',
        )
    if set(payload) != {"tool", "args"}:
        raise ToolCallParseError(
            ParseErrorCode.BAD_TOP_LEVEL_KEYS,
            'The tool call must have exactly two keys: "tool" and "args".',
        )

    name = payload["tool"]
    if not isinstance(name, str) or name not in TOOL_REGISTRY:
        known = ", ".join(tool.name for tool in TOOLS)
        raise ToolCallParseError(
            ParseErrorCode.UNKNOWN_TOOL,
            f'"tool" must be one of: {known}.',
        )
    spec = TOOL_REGISTRY[name]

    args = payload["args"]
    if not isinstance(args, dict):
        raise ToolCallParseError(
            ParseErrorCode.ARGS_NOT_OBJECT,
            '"args" must be a JSON object (use {} when there are no arguments).',
        )

    allowed = {param.name for param in spec.params}
    unknown = sorted(set(args) - allowed)
    if unknown:
        raise ToolCallParseError(
            ParseErrorCode.UNKNOWN_ARG,
            f"{name} does not take the argument {unknown[0]!r}.",
        )
    for param in spec.params:
        if param.required and param.name not in args:
            raise ToolCallParseError(
                ParseErrorCode.MISSING_ARG,
                f"{name} requires the argument {param.name!r}.",
            )
    for key, value in args.items():
        if not isinstance(value, str):
            raise ToolCallParseError(
                ParseErrorCode.BAD_ARG_TYPE,
                f"The argument {key!r} must be a JSON string (text in double quotes).",
            )

    return ToolCall(tool=name, args=dict(args))


def render_tool_docs() -> str:
    """Tool documentation for the system prompt, generated from the registry."""
    blocks: list[str] = []
    for tool in TOOLS:
        lines = [f"- {tool.name}: {tool.description}"]
        if tool.params:
            for param in tool.params:
                need = "required" if param.required else "optional"
                lines.append(f'    "{param.name}" ({need}, string): {param.description}')
        else:
            lines.append("    (no arguments)")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)
