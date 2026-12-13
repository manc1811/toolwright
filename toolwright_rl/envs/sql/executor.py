"""Sandboxed, read-only SQLite execution for policy-generated SQL.

The policy emits arbitrary text that gets executed, so the sandbox is layered:

1. the database file is opened read-only (``mode=ro``) with ``PRAGMA query_only``;
2. a statement prefix check admits only SELECT / WITH (clear error for the model);
3. an authorizer denies every action except plain reads of user tables;
4. a deterministic work budget (SQLite VM steps) bounds query cost;
5. a row cap bounds what one query can return;
6. references to the current date/time are rejected, so the same query always
   returns the same rows.

Determinism note: the work budget counts SQLite virtual-machine steps, not seconds, so
whether a query is cut off does not depend on how fast the machine is. A generous
wall-clock limit exists only as a backstop; when it fires the result is flagged
``timeout`` so the episode can be treated as non-reproducible.

Every error message produced here is shown to the model. Messages may describe the
model's own query only; nothing in this module ever sees gold SQL or gold results.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

SqlValue = int | float | str | bytes | None
Row = tuple[SqlValue, ...]

_PROGRESS_INTERVAL = 1000
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)
_DENIED_FUNCTIONS = frozenset({"random", "randomblob", "load_extension"})
_INTERNAL_TABLE_PREFIXES = ("sqlite_", "pragma_")
_FIRST_KEYWORD = re.compile(r"[A-Za-z]+")
_CLOCK_REFERENCE = re.compile(
    r"'now'|\bcurrent_(?:date|time|timestamp)\b|\bunixepoch\s*\(\s*\)", re.IGNORECASE
)


@dataclass(frozen=True)
class ExecutorLimits:
    max_rows: int = 20
    """Rows returned by one query. Larger results are cut off and flagged truncated."""
    max_vm_steps: int = 50_000_000
    """Deterministic work budget per query, in SQLite virtual-machine steps."""
    wall_clock_backstop_s: float = 30.0
    """Non-deterministic safety net; should never fire before the step budget."""
    max_query_chars: int = 4000


class ExecErrorCode(StrEnum):
    EMPTY = "empty"
    TOO_LONG = "too_long"
    NOT_SELECT = "not_select"
    MULTIPLE_STATEMENTS = "multiple_statements"
    FORBIDDEN = "forbidden"
    SQL_ERROR = "sql_error"
    NONDETERMINISTIC = "nondeterministic"
    BUDGET_EXCEEDED = "budget_exceeded"
    TIMEOUT = "timeout"


class ExecError(Exception):
    """A query that was rejected or failed. ``message`` is safe to show the model."""

    def __init__(self, code: ExecErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ExecResult:
    columns: tuple[str, ...]
    rows: tuple[Row, ...]
    truncated: bool
    """True when the query produced more rows than the cap; ``rows`` holds the first ones."""
    vm_steps: int = 0
    """Work done, in VM steps rounded down to the progress interval. Audit-only."""


def strip_leading_comments(sql: str) -> str:
    rest = sql
    while True:
        rest = rest.lstrip()
        if rest.startswith("--"):
            newline = rest.find("\n")
            rest = "" if newline == -1 else rest[newline + 1 :]
        elif rest.startswith("/*"):
            end = rest.find("*/")
            rest = "" if end == -1 else rest[end + 2 :]
        else:
            return rest


class SqlExecutor:
    """Runs read-only queries against one SQLite database file."""

    def __init__(self, db_path: Path, limits: ExecutorLimits | None = None) -> None:
        self._limits = limits or ExecutorLimits()
        # No statement cache: SQLite aligns progress callbacks to a prepared statement's
        # running step total, so a reused statement would be cut off at a different point
        # than a fresh one. Preparing every query fresh keeps the work budget exact.
        self._conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, cached_statements=0)
        self._conn.execute("PRAGMA query_only = ON")
        self._conn.set_authorizer(self._authorize)
        self._conn.set_progress_handler(self._on_progress, _PROGRESS_INTERVAL)
        self._steps = 0
        self._deadline = 0.0
        self._abort: ExecErrorCode | None = None

    @property
    def limits(self) -> ExecutorLimits:
        return self._limits

    def close(self) -> None:
        self._conn.close()

    def _authorize(
        self,
        action: int,
        arg1: str | None,
        arg2: str | None,
        db_name: str | None,
        source: str | None,
    ) -> int:
        if action in (sqlite3.SQLITE_SELECT, _SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            table = (arg1 or "").lower()
            if table.startswith(_INTERNAL_TABLE_PREFIXES):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            if (arg2 or "").lower() in _DENIED_FUNCTIONS:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _on_progress(self) -> int:
        self._steps += _PROGRESS_INTERVAL
        if self._steps > self._limits.max_vm_steps:
            self._abort = ExecErrorCode.BUDGET_EXCEEDED
            return 1
        if time.monotonic() > self._deadline:
            self._abort = ExecErrorCode.TIMEOUT
            return 1
        return 0

    def execute(self, query: str, *, max_rows: int | None = None) -> ExecResult:
        """Run ``query`` and return up to ``max_rows`` rows, or raise :class:`ExecError`."""
        cap = self._limits.max_rows if max_rows is None else max_rows

        if len(query) > self._limits.max_query_chars:
            raise ExecError(
                ExecErrorCode.TOO_LONG,
                f"The query is too long (limit {self._limits.max_query_chars} characters).",
            )
        body = strip_leading_comments(query)
        if not body:
            raise ExecError(ExecErrorCode.EMPTY, "The query is empty.")
        keyword = _FIRST_KEYWORD.match(body)
        if keyword is None or keyword.group(0).upper() not in ("SELECT", "WITH"):
            raise ExecError(
                ExecErrorCode.NOT_SELECT,
                "Only a single SELECT or WITH statement is allowed.",
            )

        if _CLOCK_REFERENCE.search(query):
            raise ExecError(
                ExecErrorCode.NONDETERMINISTIC,
                "The current date and time are not available. Use the dates stored in the data.",
            )

        self._steps = 0
        self._abort = None
        self._deadline = time.monotonic() + self._limits.wall_clock_backstop_s

        cursor: sqlite3.Cursor | None = None
        try:
            cursor = self._conn.execute(query)
            if cursor.description is None:
                raise ExecError(
                    ExecErrorCode.NOT_SELECT,
                    "Only a single SELECT or WITH statement is allowed.",
                )
            columns = tuple(str(col[0]) for col in cursor.description)
            fetched = cursor.fetchmany(cap + 1)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            raise self._translate(exc) from None
        finally:
            if cursor is not None:
                cursor.close()

        truncated = len(fetched) > cap
        rows = tuple(tuple(row) for row in fetched[:cap])
        return ExecResult(columns=columns, rows=rows, truncated=truncated, vm_steps=self._steps)

    def _translate(self, exc: Exception) -> ExecError:
        if self._abort is ExecErrorCode.BUDGET_EXCEEDED:
            return ExecError(
                ExecErrorCode.BUDGET_EXCEEDED,
                "The query was stopped because it does too much work. Make it more selective.",
            )
        if self._abort is ExecErrorCode.TIMEOUT:
            return ExecError(
                ExecErrorCode.TIMEOUT, "The query was stopped because it ran too long."
            )

        text = str(exc)
        lowered = text.lower()
        if "one statement at a time" in lowered:
            return ExecError(
                ExecErrorCode.MULTIPLE_STATEMENTS,
                "Only a single SELECT or WITH statement is allowed.",
            )
        if "not authorized" in lowered or "prohibited" in lowered or "readonly" in lowered:
            return ExecError(
                ExecErrorCode.FORBIDDEN,
                "That operation is not allowed. Only read-only queries on the listed "
                "tables are permitted.",
            )
        return ExecError(ExecErrorCode.SQL_ERROR, f"SQL error: {text}")


def format_cell(value: SqlValue, max_cell_chars: int = 80) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"x'{value.hex()}'"
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return _one_line(value, max_cell_chars)


def _one_line(text: str, max_chars: int) -> str:
    flat = text.replace("\r", "\\r").replace("\n", "\\n")
    if len(flat) > max_chars:
        return flat[:max_chars] + "…"
    return flat


def format_result(result: ExecResult, max_cell_chars: int = 80) -> str:
    """Render a result as the text the model sees."""
    lines = [" | ".join(_one_line(name, max_cell_chars) for name in result.columns)]
    lines.extend(
        " | ".join(format_cell(cell, max_cell_chars) for cell in row) for row in result.rows
    )
    count = len(result.rows)
    if result.truncated:
        lines.append(f"(showing the first {count} rows; the result has more rows)")
    else:
        lines.append(f"({count} row{'' if count == 1 else 's'})")
    return "\n".join(lines)


def result_to_dict(result: ExecResult) -> dict[str, Any]:
    """JSON-safe form of a result, for audit records."""
    return {
        "columns": list(result.columns),
        "rows": [
            [f"x'{cell.hex()}'" if isinstance(cell, bytes) else cell for cell in row]
            for row in result.rows
        ],
        "truncated": result.truncated,
        "vm_steps": result.vm_steps,
    }
