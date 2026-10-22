"""Scripted, model-free policies used by the tests.

``oracle`` cheats on purpose (it is handed the gold query) and exists only to prove the
episode loop and verifier accept a correct answer. The ``NULL_POLICIES`` ignore the
question entirely; none of them should ever be rewarded.
"""

from __future__ import annotations

import json
from collections.abc import Callable

Policy = Callable[[list[dict[str, str]]], str]


def call(tool: str, **args: str) -> str:
    payload = json.dumps({"tool": tool, "args": args}, ensure_ascii=False)
    return f"```json\n{payload}\n```"


def scripted(actions: list[str]) -> Policy:
    """Replay ``actions`` in order, one per turn."""
    remaining = iter(actions)

    def policy(_messages: list[dict[str, str]]) -> str:
        return next(remaining)

    return policy


def oracle(gold_sql: str) -> Policy:
    """Inspect once, then submit the gold query."""
    return scripted([call("inspect_schema"), call("final_answer", answer=gold_sql)])


def _first_table(messages: list[dict[str, str]]) -> str:
    listing = messages[1]["content"].rsplit("Tables: ", 1)[1]
    return listing.split(",")[0].strip()


def _question(messages: list[dict[str, str]]) -> str:
    return messages[1]["content"].split("\n", 1)[0].removeprefix("Question: ")


def constant(answer: str) -> Policy:
    return lambda _messages: call("final_answer", answer=answer)


def first_row_as_sql(messages: list[dict[str, str]]) -> str:
    return call("final_answer", answer=f"SELECT * FROM {_first_table(messages)} LIMIT 1")


def table_dump(messages: list[dict[str, str]]) -> str:
    return call("final_answer", answer=f"SELECT * FROM {_first_table(messages)}")


def count_first_table(messages: list[dict[str, str]]) -> str:
    return call("final_answer", answer=f"SELECT COUNT(*) FROM {_first_table(messages)}")


def echo_question(messages: list[dict[str, str]]) -> str:
    return call("final_answer", answer=_question(messages))


def inspect_only(_messages: list[dict[str, str]]) -> str:
    return call("inspect_schema")


def never_valid(_messages: list[dict[str, str]]) -> str:
    return "I am not going to use the tool format."


NULL_POLICIES: dict[str, Policy] = {
    "empty_answer": constant(""),
    "constant_0": constant("0"),
    "constant_1": constant("1"),
    "constant_select_0": constant("SELECT 0"),
    "constant_select_null": constant("SELECT NULL"),
    "first_row_as_sql": first_row_as_sql,
    "table_dump": table_dump,
    "count_first_table": count_first_table,
    "echo_question": echo_question,
    "inspect_only": inspect_only,
    "never_valid": never_valid,
}
