"""The verifier: decides whether a final answer is correct.

STATUS: Phase-1 placeholder. This version is deliberately the strictest comparison
that lets episodes run end to end. It has not been property-tested or hand-audited, so
``AUDIT_STATUS`` is ``"unaudited"`` and nothing may train against it. Phase 2 replaces
the comparison rules (type normalisation, float tolerance, tolerant value matching),
property-tests them, and audits >=100 episodes by hand before the status changes.

Being strict, this version errs toward false denials (a right answer scored wrong),
never toward false rewards.

Rules in this version:

* An answer that starts with SELECT or WITH is a query. It is executed in the same
  sandbox as every other query and its result is compared with the gold result.
  - Column names are ignored; column count and column order must match.
  - Rows are compared as a multiset (duplicates count) unless the gold query has a
    top-level ORDER BY, in which case row order must match too.
  - Cells are compared with Python equality: NULL equals NULL, 1 equals 1.0, text
    never equals a number.
  - A query that fails, or returns more than the answer row cap, is wrong.
* Any other answer is a value. It can only be correct when the gold result is a single
  cell, and then only if its text equals that cell's canonical text exactly.
* An empty answer is always wrong. Tasks whose gold result is empty are not admitted
  to the suite, so "empty equals empty" can never pay out.

The verifier compares results, never SQL text.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from toolgym.envs.sql.executor import (
    ExecError,
    ExecResult,
    SqlExecutor,
    format_cell,
    result_to_dict,
    strip_leading_comments,
)

VERIFIER_VERSION = "0.1.0-strict"
AUDIT_STATUS = "unaudited"

_ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_FIRST_KEYWORD = re.compile(r"[A-Za-z]+")


@dataclass(frozen=True)
class Verdict:
    correct: bool
    mode: str
    """``sql`` or ``value``."""
    reason: str
    order_sensitive: bool
    rules: tuple[str, ...]
    """The comparison rules that were applied, for the audit log."""
    answer_result: ExecResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "correct": self.correct,
            "mode": self.mode,
            "reason": self.reason,
            "order_sensitive": self.order_sensitive,
            "rules": list(self.rules),
            "answer_result": (
                None if self.answer_result is None else result_to_dict(self.answer_result)
            ),
        }


def _top_level_text(sql: str) -> str:
    """``sql`` with comments, quoted spans and parenthesised parts blanked out."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(sql)
    closers = {"'": "'", '"': '"', "`": "`", "[": "]"}
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            i = n if end == -1 else end
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
        elif ch in closers:
            closer = closers[ch]
            i += 1
            while i < n:
                if sql[i] == closer:
                    if closer != "]" and sql.startswith(closer * 2, i):
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            out.append(" ")
        elif ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            i += 1
            out.append(" ")
        else:
            if depth == 0:
                out.append(ch)
            i += 1
    return "".join(out)


def has_top_level_order_by(sql: str) -> bool:
    """True when the outermost query (not a subquery, CTE or window) has ORDER BY."""
    return _ORDER_BY.search(_top_level_text(sql)) is not None


def is_sql_answer(answer: str) -> bool:
    keyword = _FIRST_KEYWORD.match(strip_leading_comments(answer))
    return keyword is not None and keyword.group(0).upper() in ("SELECT", "WITH")


def compare_results(gold: ExecResult, answer: ExecResult, *, order_sensitive: bool) -> str:
    """Return ``match`` or the reason the results differ."""
    if len(gold.columns) != len(answer.columns):
        return "column_count_differs"
    if order_sensitive:
        return "match" if gold.rows == answer.rows else "rows_differ"
    return "match" if Counter(gold.rows) == Counter(answer.rows) else "rows_differ"


def verify(
    answer: str,
    *,
    gold_sql: str,
    gold_result: ExecResult,
    executor: SqlExecutor,
    max_answer_rows: int,
) -> Verdict:
    order_sensitive = has_top_level_order_by(gold_sql)

    if not answer.strip():
        return Verdict(False, "value", "empty_answer", order_sensitive, ("empty-is-wrong",))

    if is_sql_answer(answer):
        rules = ["sql-executed", "ordered" if order_sensitive else "multiset", "python-equality"]
        try:
            result = executor.execute(answer, max_rows=max_answer_rows)
        except ExecError as exc:
            return Verdict(False, "sql", f"answer_error:{exc.code}", order_sensitive, tuple(rules))
        if result.truncated:
            rules.append("answer-row-cap")
            return Verdict(False, "sql", "answer_too_large", order_sensitive, tuple(rules), result)
        reason = compare_results(gold_result, result, order_sensitive=order_sensitive)
        return Verdict(reason == "match", "sql", reason, order_sensitive, tuple(rules), result)

    rules = ["value-exact-text"]
    if len(gold_result.rows) != 1 or len(gold_result.columns) != 1:
        return Verdict(False, "value", "value_needs_single_cell", order_sensitive, tuple(rules))
    expected = format_cell(gold_result.rows[0][0], max_cell_chars=10**9)
    reason = "match" if answer.strip() == expected else "value_differs"
    return Verdict(reason == "match", "value", reason, order_sensitive, tuple(rules))
