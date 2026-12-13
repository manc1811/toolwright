"""The verifier: decides whether a final answer is correct.

STATUS: version 0.2.0 implements the approved comparison rules (``docs/verifier_rules.md``,
taken from ``docs/research/design-brainstorm.md`` section 5). It is property-tested but
has NOT been hand-audited, so ``AUDIT_STATUS`` stays ``"unaudited"`` and nothing may be
trained against it for a reported result. The 100-episode hand audit flips the status.

How an answer is judged:

* An answer that starts with SELECT or WITH is a **query**. It runs in the same sandbox
  as every other query (with its own row ceiling) and its result is compared with the
  gold result.
* Any other answer is a **value**. It is parsed strictly into a result set: a JSON
  scalar or bare text is one cell, a flat list is one column, a list of lists is a
  table. Nothing is extracted from prose, nothing is substring-matched.
* Both kinds then go through the **same comparator**, so there is one set of rules to
  test and audit. Every rule is gold-driven: the gold cell decides which tolerance
  applies, never the answer.

The verifier compares results, never SQL text. Errors never match anything.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from toolwright_rl.envs.sql.executor import (
    ExecError,
    ExecResult,
    SqlExecutor,
    result_to_dict,
    strip_leading_comments,
)

VERIFIER_VERSION = "0.2.0"
AUDIT_STATUS = "unaudited"

MAX_VALUE_ANSWER_CHARS = 10_000
"""A value answer longer than this is a mismatch (answer stuffing guard)."""
FLOAT_REL_TOL = 1e-9
FLOAT_ABS_TOL = 1e-9

_ORDER_BY = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_FIRST_KEYWORD = re.compile(r"[A-Za-z]+")
_CANONICAL_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_ISO_DATE = re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})")
# The closed list of date renderings accepted when (and only when) the gold cell is an
# ISO date. Ambiguous forms such as 03/05/2024 are deliberately absent.
_DATE_RENDERINGS = (
    re.compile(r"([0-9]{4})-([0-9]{2})-([0-9]{2})"),
    re.compile(r"([0-9]{4})/([0-9]{1,2})/([0-9]{1,2})"),
    re.compile(r"([0-9]{4})年([0-9]{1,2})月([0-9]{1,2})日"),
)

Cell = Any
"""A result cell: None, bool (value answers only), int, float, str or bytes."""
Rows = tuple[tuple[Cell, ...], ...]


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


# --- order sensitivity and answer kind ------------------------------------------------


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


# --- cell rules ---------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Rule T1: NFKC plus trimming outer whitespace. Nothing else (no case or kana folding)."""
    return unicodedata.normalize("NFKC", text).strip()


def _as_number(cell: Cell) -> int | float | Fraction | None:
    """The numeric value of a cell, or None when the cell is not a number.

    Rule N1: ints and finite floats are numbers. Rule N2: text in canonical decimal form
    (no leading zeros, no exponent, no separators or units) is a number. Booleans are
    never numbers (rule B1).
    """
    if isinstance(cell, bool):
        return None
    if isinstance(cell, int):
        return cell
    if isinstance(cell, float):
        return cell if math.isfinite(cell) else None
    if isinstance(cell, str):
        text = normalize_text(cell)
        if _CANONICAL_NUMBER.fullmatch(text):
            try:
                return Fraction(text)
            except ValueError:  # beyond Python's int-from-text digit limit
                return None
        return None
    return None


def _iso_date(text: str) -> _dt.date | None:
    match = _ISO_DATE.fullmatch(normalize_text(text))
    return _valid_date(match)


def _valid_date(match: re.Match[str] | None) -> _dt.date | None:
    if match is None:
        return None
    try:
        return _dt.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _answer_date(text: str) -> _dt.date | None:
    normalized = normalize_text(text)
    for pattern in _DATE_RENDERINGS:
        parsed = _valid_date(pattern.fullmatch(normalized))
        if parsed is not None:
            return parsed
    return None


def _is_float_cell(cell: Cell) -> bool:
    return isinstance(cell, float)


def _is_date_cell(cell: Cell) -> bool:
    return isinstance(cell, str) and _iso_date(cell) is not None


def cell_equal(gold: Cell, answer: Cell) -> bool:
    """Whether one answer cell equals one gold cell. Direction matters: gold decides."""
    if gold is None or answer is None:
        return gold is None and answer is None  # rule U1: NULL equals only NULL
    if isinstance(gold, bool) or isinstance(answer, bool):
        return isinstance(gold, bool) and isinstance(answer, bool) and gold == answer
    if isinstance(gold, bytes) or isinstance(answer, bytes):
        return isinstance(gold, bytes) and isinstance(answer, bytes) and gold == answer

    if isinstance(gold, float):
        number = _as_number(answer)
        if not math.isfinite(gold) or number is None:
            return False
        # Rule F1: tolerance applies only when the gold cell is a float.
        return math.isclose(float(number), gold, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL)

    gold_number = _as_number(gold)
    if gold_number is not None:
        answer_number = _as_number(answer)
        # Rule N3: exact numeric equality (Python compares int, float and Fraction exactly).
        return answer_number is not None and answer_number == gold_number

    if isinstance(gold, str):
        gold_date = _iso_date(gold)
        if gold_date is not None and isinstance(answer, str):
            # Rule D1: the gold is an ISO date, so a closed list of renderings is accepted.
            return _answer_date(answer) == gold_date
        return isinstance(answer, str) and normalize_text(answer) == normalize_text(gold)
    return False


class _Unmatchable:
    """A hash key that equals nothing, not even another instance (NaN, infinities)."""

    __slots__ = ()


def _exact_key(cell: Cell) -> Hashable:
    """A hash key consistent with ``cell_equal`` when the gold has no float or date cells."""
    if cell is None:
        return ("null",)
    if isinstance(cell, bool):
        return ("bool", cell)
    if isinstance(cell, bytes):
        return ("bytes", cell)
    number = _as_number(cell)
    if number is not None:
        return ("num", Fraction(number))
    if isinstance(cell, float):
        return _Unmatchable()
    if isinstance(cell, str):
        return ("text", normalize_text(cell))
    return _Unmatchable()


def _rows_equal(gold_row: Sequence[Cell], answer_row: Sequence[Cell]) -> bool:
    return all(cell_equal(g, a) for g, a in zip(gold_row, answer_row, strict=True))


def _multiset_match(gold: Rows, answer: Rows) -> bool:
    """Rule R1: rows match as a multiset (duplicates count)."""
    if not any(_is_float_cell(c) or _is_date_cell(c) for row in gold for c in row):
        gold_keys = Counter(tuple(_exact_key(c) for c in row) for row in gold)
        answer_keys = Counter(tuple(_exact_key(c) for c in row) for row in answer)
        return gold_keys == answer_keys
    # Tolerant cells cannot be hashed safely, so find a perfect bipartite matching
    # between gold rows and answer rows (Kuhn's algorithm; results are at most a few
    # hundred rows).
    candidates = [[j for j, a in enumerate(answer) if _rows_equal(g, a)] for g in gold]
    owner: list[int | None] = [None] * len(answer)

    def assign(i: int, seen: set[int]) -> bool:
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            current = owner[j]
            if current is None or assign(current, seen):
                owner[j] = i
                return True
        return False

    return all(assign(i, set()) for i in range(len(gold)))


def compare_rows(gold: Rows, answer: Rows, *, order_sensitive: bool) -> str:
    """Return ``match`` or the reason two result sets differ (columns are positional)."""
    gold_width = {len(row) for row in gold}
    answer_width = {len(row) for row in answer}
    if gold_width and answer_width and gold_width != answer_width:
        return "column_count_differs"
    if len(gold) != len(answer):
        return "row_count_differs"
    if order_sensitive:
        ok = all(_rows_equal(g, a) for g, a in zip(gold, answer, strict=True))
    else:
        ok = _multiset_match(gold, answer)
    return "match" if ok else "rows_differ"


def compare_results(gold: ExecResult, answer: ExecResult, *, order_sensitive: bool) -> str:
    """Compare two executed results. Column names are ignored (rule C2)."""
    if len(gold.columns) != len(answer.columns):
        return "column_count_differs"
    return compare_rows(gold.rows, answer.rows, order_sensitive=order_sensitive)


# --- value answers ------------------------------------------------------------------


class ValueParseError(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _reject_constant(token: str) -> Any:
    raise ValueParseError("value_non_finite")


def _check_scalar(value: Any) -> Cell:
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueParseError("value_non_finite")
        return value
    raise ValueParseError("value_shape_invalid")


def parse_value_answer(answer: str, gold_shape: tuple[int, int]) -> Rows:
    """Parse a value answer into rows. Strict: anything ambiguous is a mismatch.

    Rule V1: text that is valid JSON is read as JSON; any other text is one text cell.
    Rule V2: a scalar is 1x1; a flat list is one column, except that when the gold is a
    single row of k > 1 columns a flat list of length k is that row; a list of lists is
    a table. Deeper nesting and objects are rejected.
    """
    if len(answer) > MAX_VALUE_ANSWER_CHARS:
        raise ValueParseError("value_too_large")
    text = answer.strip()
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except ValueParseError:
        raise
    except ValueError:
        return ((text,),)

    if not isinstance(data, list):
        return ((_check_scalar(data),),)
    if all(isinstance(item, list) for item in data) and data:
        return tuple(tuple(_check_scalar(cell) for cell in row) for row in data)
    if any(isinstance(item, list | dict) for item in data):
        raise ValueParseError("value_shape_invalid")
    cells = tuple(_check_scalar(item) for item in data)
    gold_rows, gold_columns = gold_shape
    if gold_rows == 1 and gold_columns > 1 and len(cells) == gold_columns:
        return (cells,)
    return tuple((cell,) for cell in cells)


# --- the verdict --------------------------------------------------------------------


def verify(
    answer: str,
    *,
    gold_sql: str,
    gold_result: ExecResult,
    executor: SqlExecutor,
    max_answer_rows: int,
) -> Verdict:
    order_sensitive = has_top_level_order_by(gold_sql)
    ordering = "R2-ordered" if order_sensitive else "R1-multiset"

    if not answer.strip():
        return Verdict(False, "value", "empty_answer", order_sensitive, ("E1-empty-is-wrong",))

    if is_sql_answer(answer):
        rules = ["Q1-sql-executed", ordering]
        try:
            result = executor.execute(answer, max_rows=max_answer_rows)
        except ExecError as exc:
            rules.append("E2-error-never-matches")
            return Verdict(False, "sql", f"answer_error:{exc.code}", order_sensitive, tuple(rules))
        if result.truncated:
            rules.append("Q2-answer-row-ceiling")
            return Verdict(False, "sql", "answer_too_large", order_sensitive, tuple(rules), result)
        reason = compare_results(gold_result, result, order_sensitive=order_sensitive)
        return Verdict(reason == "match", "sql", reason, order_sensitive, tuple(rules), result)

    rules = ["V1-strict-value-parse", ordering]
    gold_shape = (len(gold_result.rows), len(gold_result.columns))
    try:
        rows = parse_value_answer(answer, gold_shape)
    except ValueParseError as exc:
        return Verdict(False, "value", exc.reason, order_sensitive, tuple(rules))
    if len(rows) > max_answer_rows:
        return Verdict(False, "value", "value_too_large", order_sensitive, tuple(rules))
    if any(len(row) != len(gold_result.columns) for row in rows):
        return Verdict(False, "value", "column_count_differs", order_sensitive, tuple(rules))
    reason = compare_rows(gold_result.rows, rows, order_sensitive=order_sensitive)
    return Verdict(reason == "match", "value", reason, order_sensitive, tuple(rules))
