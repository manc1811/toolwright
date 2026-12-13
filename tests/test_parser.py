"""The tool-call parser must be strict: every near-miss is an error, never a guess."""

from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolwright_rl.core.tools import (
    MAX_ACTION_CHARS,
    TOOL_REGISTRY,
    TOOLS,
    ParseErrorCode,
    ToolCall,
    ToolCallParseError,
    parse_tool_call,
    render_tool_docs,
)


def fenced(body: str, tag: str = "json") -> str:
    return f"```{tag}\n{body}\n```"


def call(tool: str, **args: str) -> str:
    return fenced(json.dumps({"tool": tool, "args": args}))


def code_of(text: str) -> ParseErrorCode:
    with pytest.raises(ToolCallParseError) as raised:
        parse_tool_call(text)
    return raised.value.code


# --- accepted forms -------------------------------------------------------------------


def test_minimal_call() -> None:
    assert parse_tool_call(call("inspect_schema")) == ToolCall("inspect_schema", {})


def test_call_with_argument() -> None:
    parsed = parse_tool_call(call("execute_sql", query="SELECT 1"))
    assert parsed == ToolCall("execute_sql", {"query": "SELECT 1"})


def test_optional_argument_present() -> None:
    assert parse_tool_call(call("inspect_schema", table="orders")).args == {"table": "orders"}


def test_bare_fence_is_accepted() -> None:
    text = fenced('{"tool": "inspect_schema", "args": {}}', tag="")
    assert parse_tool_call(text).tool == "inspect_schema"


def test_prose_around_the_block_is_allowed() -> None:
    text = "I should look at the tables first.\n\n" + call("inspect_schema") + "\n\nDone."
    assert parse_tool_call(text).tool == "inspect_schema"


def test_multiline_json_and_crlf_line_endings() -> None:
    text = '```json\r\n{\r\n  "tool": "final_answer",\r\n  "args": {"answer": "42"}\r\n}\r\n```\r\n'
    assert parse_tool_call(text) == ToolCall("final_answer", {"answer": "42"})


def test_trailing_spaces_after_fence_marker() -> None:
    text = '```json  \n{"tool": "inspect_schema", "args": {}}\n```\t'
    assert parse_tool_call(text).tool == "inspect_schema"


def test_japanese_text_survives() -> None:
    parsed = parse_tool_call(call("final_answer", answer="東京都"))
    assert parsed.args["answer"] == "東京都"


def test_sql_with_newlines_inside_a_json_string() -> None:
    query = "SELECT name\nFROM customers\nWHERE id = 1"
    assert parse_tool_call(call("execute_sql", query=query)).args["query"] == query


# --- rejected forms -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ParseErrorCode.NO_BLOCK),
        ("I think the answer is 42.", ParseErrorCode.NO_BLOCK),
        ('{"tool": "inspect_schema", "args": {}}', ParseErrorCode.NO_BLOCK),
        ('~~~json\n{"tool": "inspect_schema", "args": {}}\n~~~', ParseErrorCode.NO_BLOCK),
        ('```json\n{"tool": "inspect_schema", "args": {}}', ParseErrorCode.UNCLOSED_BLOCK),
        ('```json {"tool": "inspect_schema", "args": {}} ```', ParseErrorCode.MALFORMED_FENCE),
        ('```json\n{"tool": "inspect_schema", "args": {}}```', ParseErrorCode.MALFORMED_FENCE),
        (
            '  ```json\n{"tool": "inspect_schema", "args": {}}\n  ```',
            ParseErrorCode.MALFORMED_FENCE,
        ),
        ('````json\n{"tool": "inspect_schema", "args": {}}\n````', ParseErrorCode.MALFORMED_FENCE),
        (fenced('{"tool": "inspect_schema", "args": {}}', tag="sql"), ParseErrorCode.BAD_FENCE_TAG),
        (
            fenced('{"tool": "inspect_schema", "args": {}}', tag="JSON"),
            ParseErrorCode.BAD_FENCE_TAG,
        ),
        ('```json\n{"tool": "inspect_schema", "args": {}}\n```json', ParseErrorCode.BAD_FENCE_TAG),
    ],
)
def test_fence_errors(text: str, expected: ParseErrorCode) -> None:
    assert code_of(text) == expected


def test_two_blocks_are_rejected_even_if_both_are_valid() -> None:
    text = call("inspect_schema") + "\n" + call("final_answer", answer="1")
    assert code_of(text) == ParseErrorCode.MULTIPLE_BLOCKS


def test_three_fence_markers_are_rejected() -> None:
    assert code_of(call("inspect_schema") + "\n```") == ParseErrorCode.MULTIPLE_BLOCKS


@pytest.mark.parametrize(
    "body",
    [
        "",
        "not json",
        "{'tool': 'inspect_schema', 'args': {}}",
        '{"tool": "inspect_schema", "args": {},}',
        '{"tool": "inspect_schema", "args": {}} extra',
        '{"tool": "inspect_schema", "args": {}}\n{"tool": "inspect_schema", "args": {}}',
        '{"tool": "final_answer", "args": {"answer": NaN}}',
        '{"tool": "final_answer", "args": {"answer": Infinity}}',
        '{"tool": "inspect_schema", "args": {} // comment\n}',
        '{tool: "inspect_schema", args: {}}',
        "[" * 100_000,
    ],
)
def test_invalid_json(body: str) -> None:
    # The deeply nested case exceeds the length guard; shorten it so JSON depth is what fails.
    if len(body) > MAX_ACTION_CHARS - 20:
        body = body[: MAX_ACTION_CHARS - 20]
    assert code_of(fenced(body)) == ParseErrorCode.INVALID_JSON


@pytest.mark.parametrize(
    "body",
    [
        '{"tool": "inspect_schema", "tool": "final_answer", "args": {}}',
        '{"tool": "execute_sql", "args": {"query": "SELECT 1", "query": "SELECT 2"}}',
    ],
)
def test_duplicate_keys_are_rejected(body: str) -> None:
    assert code_of(fenced(body)) == ParseErrorCode.DUPLICATE_KEY


@pytest.mark.parametrize("body", ["[]", '"inspect_schema"', "42", "null", "true"])
def test_non_object_payload(body: str) -> None:
    assert code_of(fenced(body)) == ParseErrorCode.NOT_AN_OBJECT


@pytest.mark.parametrize(
    "body",
    [
        "{}",
        '{"tool": "inspect_schema"}',
        '{"args": {}}',
        '{"tool": "inspect_schema", "args": {}, "reason": "look"}',
        '{"name": "inspect_schema", "arguments": {}}',
        '{"Tool": "inspect_schema", "args": {}}',
    ],
)
def test_top_level_keys_must_be_exactly_tool_and_args(body: str) -> None:
    assert code_of(fenced(body)) == ParseErrorCode.BAD_TOP_LEVEL_KEYS


@pytest.mark.parametrize(
    "tool",
    ['"run_sql"', '"Execute_SQL"', '"execute_sql "', '""', "null", "1", '["execute_sql"]'],
)
def test_unknown_tool(tool: str) -> None:
    assert code_of(fenced(f'{{"tool": {tool}, "args": {{}}}}')) == ParseErrorCode.UNKNOWN_TOOL


@pytest.mark.parametrize("args", ["null", "[]", '"SELECT 1"', "1"])
def test_args_must_be_an_object(args: str) -> None:
    body = f'{{"tool": "execute_sql", "args": {args}}}'
    assert code_of(fenced(body)) == ParseErrorCode.ARGS_NOT_OBJECT


def test_missing_required_argument() -> None:
    assert code_of(call("execute_sql")) == ParseErrorCode.MISSING_ARG
    assert code_of(call("final_answer")) == ParseErrorCode.MISSING_ARG


def test_unknown_argument() -> None:
    assert code_of(call("execute_sql", query="SELECT 1", limit="5")) == ParseErrorCode.UNKNOWN_ARG
    assert code_of(call("execute_sql", sql="SELECT 1")) == ParseErrorCode.UNKNOWN_ARG
    assert code_of(call("inspect_schema", table_name="orders")) == ParseErrorCode.UNKNOWN_ARG


@pytest.mark.parametrize("value", ["42", "4.5", "null", "true", '["a"]', '{"a": "b"}'])
def test_arguments_must_be_strings(value: str) -> None:
    body = f'{{"tool": "final_answer", "args": {{"answer": {value}}}}}'
    assert code_of(fenced(body)) == ParseErrorCode.BAD_ARG_TYPE


def test_optional_argument_may_not_be_null() -> None:
    body = '{"tool": "inspect_schema", "args": {"table": null}}'
    assert code_of(fenced(body)) == ParseErrorCode.BAD_ARG_TYPE


def test_overlong_reply() -> None:
    assert code_of("x" * (MAX_ACTION_CHARS + 1)) == ParseErrorCode.TOO_LONG


# --- properties -----------------------------------------------------------------------


def outcome(text: str) -> ToolCall | ToolCallParseError:
    try:
        return parse_tool_call(text)
    except ToolCallParseError as exc:
        return exc


@given(st.text())
def test_parser_never_crashes(text: str) -> None:
    result = outcome(text)
    if isinstance(result, ToolCall):
        assert result.tool in TOOL_REGISTRY
    else:
        assert isinstance(result.code, ParseErrorCode)
        assert result.message


@given(
    st.sampled_from(["query", "answer"]),
    st.text(max_size=300).filter(lambda v: "```" not in v),
)
def test_round_trip_of_any_string_argument(param: str, value: str) -> None:
    tool = "execute_sql" if param == "query" else "final_answer"
    parsed = parse_tool_call(call(tool, **{param: value}))
    assert parsed == ToolCall(tool, {param: value})


@pytest.mark.parametrize("value", ["```", "SELECT 1 -- ```", "a```b"])
def test_an_argument_containing_a_fence_marker_is_refused(value: str) -> None:
    """A known limit of the contract, found by Hypothesis on 2026-10-22.

    Three backticks inside an argument put a fence marker in the middle of the JSON line,
    and the parser refuses any marker that is not on its own line. Loosening that would
    widen the parser's leniency, a reward-hacking surface; SQL and answers never need
    three backticks, so the call is refused with a message instead.
    """
    with pytest.raises(ToolCallParseError) as caught:
        parse_tool_call(call("execute_sql", query=value))
    assert caught.value.code == ParseErrorCode.MALFORMED_FENCE


@given(st.text(max_size=200))
def test_error_messages_never_echo_arbitrary_reply_text(text: str) -> None:
    """Errors describe the problem; they do not quote long stretches of the reply."""
    result = outcome(text)
    if isinstance(result, ToolCallParseError):
        assert len(result.message) < 200


# --- registry -------------------------------------------------------------------------


def test_exactly_three_tools() -> None:
    assert [tool.name for tool in TOOLS] == ["inspect_schema", "execute_sql", "final_answer"]
    assert [tool.name for tool in TOOLS if tool.terminal] == ["final_answer"]


def test_tool_docs_come_from_the_registry() -> None:
    docs = render_tool_docs()
    for tool in TOOLS:
        assert tool.name in docs
        for param in tool.params:
            assert f'"{param.name}"' in docs
