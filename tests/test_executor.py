"""Executor guards: the sandbox must refuse everything except bounded, read-only reads."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from toolwright_rl.envs.sql.executor import (
    ExecError,
    ExecErrorCode,
    ExecResult,
    ExecutorLimits,
    SqlExecutor,
    format_result,
    result_to_dict,
)


def code_of(executor: SqlExecutor, query: str) -> ExecErrorCode:
    with pytest.raises(ExecError) as raised:
        executor.execute(query)
    return raised.value.code


# --- what is allowed ------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "SELECT count(*) FROM item",
        "select name from item where price is null",
        "  \n-- a comment\n/* another */ SELECT 1;",
        "WITH t AS (SELECT item_id, sum(qty) AS q FROM sale GROUP BY item_id) "
        "SELECT i.name, t.q FROM item i JOIN t ON t.item_id = i.id ORDER BY t.q DESC, i.name",
        "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c WHERE n < 5) SELECT n FROM c",
        "SELECT name, row_number() OVER (ORDER BY price DESC) FROM item",
        "SELECT name FROM item WHERE id IN (SELECT item_id FROM sale WHERE qty = 12)",
        "SELECT upper(name), round(price, 1), coalesce(price, 0), strftime('%Y', '2024-05-01') FROM item",
        "SELECT 1 UNION SELECT 2",
    ],
)
def test_read_queries_run(toy_executor: SqlExecutor, query: str) -> None:
    result = toy_executor.execute(query)
    assert result.columns
    assert result.rows


def test_values_keep_their_sql_types(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT 1, 1.5, 'x', NULL")
    assert result.rows == ((1, 1.5, "x", None),)
    assert [type(cell) for cell in result.rows[0]] == [int, float, str, type(None)]


def test_empty_result_is_a_result_not_an_error(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT name FROM item WHERE id < 0")
    assert result.rows == ()
    assert result.columns == ("name",)
    assert not result.truncated


# --- row cap --------------------------------------------------------------------------


def test_row_cap_truncates_and_flags(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT id FROM item ORDER BY id")
    assert [row[0] for row in result.rows] == [1, 2, 3, 4, 5]
    assert result.truncated


def test_result_exactly_at_the_cap_is_not_truncated(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT id FROM item ORDER BY id LIMIT 5")
    assert len(result.rows) == 5
    assert not result.truncated


def test_row_cap_can_be_overridden_per_call(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT id FROM item", max_rows=50)
    assert len(result.rows) == 50
    assert result.truncated


# --- statement whitelist --------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM item",
        "UPDATE item SET price = 0",
        "INSERT INTO item VALUES (9999, 'x', 1)",
        "DROP TABLE item",
        "CREATE TABLE evil (x)",
        "ALTER TABLE item ADD COLUMN evil",
        "PRAGMA table_info(item)",
        "PRAGMA query_only = OFF",
        "ATTACH DATABASE '/tmp/evil.db' AS evil",
        "VACUUM",
        "EXPLAIN SELECT 1",
        "VALUES (1)",
        "SELEC 1",
        "BEGIN",
        "(SELECT 1)",
    ],
)
def test_non_select_statements_are_refused(toy_executor: SqlExecutor, query: str) -> None:
    assert code_of(toy_executor, query) == ExecErrorCode.NOT_SELECT


@pytest.mark.parametrize(
    "query",
    [
        "WITH t AS (SELECT 1) DELETE FROM item",
        "WITH t AS (SELECT 1) INSERT INTO item VALUES (9999, 'x', 1)",
        "WITH t AS (SELECT 1) UPDATE item SET price = 0",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM sqlite_schema",
        "SELECT sql FROM main.sqlite_master",
        "SELECT * FROM pragma_table_info('item')",
        "SELECT * FROM pragma_database_list",
        "SELECT random()",
        "SELECT randomblob(4)",
        "SELECT load_extension('evil')",
    ],
)
def test_forbidden_reads_and_disguised_writes(toy_executor: SqlExecutor, query: str) -> None:
    assert code_of(toy_executor, query) == ExecErrorCode.FORBIDDEN


@pytest.mark.parametrize(
    "query",
    ["SELECT 1; SELECT 2", "SELECT 1; DROP TABLE item", "SELECT 1; DELETE FROM item;"],
)
def test_multiple_statements_are_refused(toy_executor: SqlExecutor, query: str) -> None:
    assert code_of(toy_executor, query) == ExecErrorCode.MULTIPLE_STATEMENTS


@pytest.mark.parametrize("query", ["", "   ", "-- nothing here", "/* nothing */"])
def test_empty_query(toy_executor: SqlExecutor, query: str) -> None:
    assert code_of(toy_executor, query) == ExecErrorCode.EMPTY


def test_nothing_was_written(toy_db: Path, toy_executor: SqlExecutor) -> None:
    for query in ("DELETE FROM item", "WITH t AS (SELECT 1) DELETE FROM item", "DROP TABLE item"):
        with pytest.raises(ExecError):
            toy_executor.execute(query)
    conn = sqlite3.connect(toy_db)
    assert conn.execute("SELECT count(*) FROM item").fetchone() == (500,)
    assert conn.execute("SELECT count(*) FROM sale").fetchone() == (5000,)
    conn.close()


def test_database_file_is_opened_read_only(toy_db: Path) -> None:
    """Even without the authorizer, the connection itself cannot write."""
    executor = SqlExecutor(toy_db)
    executor._conn.set_authorizer(None)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        executor._conn.execute("DELETE FROM item")
    executor.close()


# --- determinism and resource guards --------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "SELECT date('now')",
        "SELECT datetime('NOW', '-1 day')",
        "SELECT CURRENT_TIMESTAMP",
        "SELECT current_date",
        "SELECT CURRENT_TIME",
        "SELECT unixepoch()",
        "SELECT julianday('now') - julianday('2024-01-01')",
    ],
)
def test_clock_references_are_refused(toy_executor: SqlExecutor, query: str) -> None:
    assert code_of(toy_executor, query) == ExecErrorCode.NONDETERMINISTIC


def test_date_functions_on_stored_values_still_work(toy_executor: SqlExecutor) -> None:
    result = toy_executor.execute("SELECT date('2024-03-01', '+1 day'), unixepoch('2024-01-01')")
    assert result.rows == (("2024-03-02", 1704067200),)


def test_runaway_cross_join_hits_the_work_budget(toy_db: Path) -> None:
    executor = SqlExecutor(toy_db, ExecutorLimits(max_vm_steps=200_000))
    assert code_of(executor, "SELECT count(*) FROM sale a, sale b") == ExecErrorCode.BUDGET_EXCEEDED
    executor.close()


def test_infinite_recursion_hits_the_work_budget(toy_db: Path) -> None:
    executor = SqlExecutor(toy_db, ExecutorLimits(max_vm_steps=200_000))
    query = "WITH RECURSIVE c(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM c) SELECT count(*) FROM c"
    assert code_of(executor, query) == ExecErrorCode.BUDGET_EXCEEDED
    executor.close()


def test_work_budget_is_deterministic(toy_db: Path) -> None:
    """The same query costs the same number of steps every time, and resets per query."""
    executor = SqlExecutor(toy_db)
    query = "SELECT item_id, sum(qty) FROM sale GROUP BY item_id ORDER BY 2 DESC"
    steps = [executor.execute(query).vm_steps for _ in range(3)]
    assert len(set(steps)) == 1
    assert steps[0] > 0
    assert executor.execute("SELECT 1").vm_steps == 0
    executor.close()


def test_executor_survives_an_aborted_query(toy_db: Path) -> None:
    executor = SqlExecutor(toy_db, ExecutorLimits(max_vm_steps=200_000))
    with pytest.raises(ExecError):
        executor.execute("SELECT count(*) FROM sale a, sale b")
    assert executor.execute("SELECT count(*) FROM item").rows == ((500,),)
    executor.close()


def test_wall_clock_backstop_is_flagged_as_timeout(toy_db: Path) -> None:
    executor = SqlExecutor(toy_db, ExecutorLimits(wall_clock_backstop_s=0.0))
    assert code_of(executor, "SELECT count(*) FROM sale a, sale b") == ExecErrorCode.TIMEOUT
    executor.close()


def test_overlong_query(toy_db: Path) -> None:
    executor = SqlExecutor(toy_db, ExecutorLimits(max_query_chars=50))
    assert code_of(executor, "SELECT 1 " + "-- pad" * 20) == ExecErrorCode.TOO_LONG
    executor.close()


# --- errors are about the model's own query -------------------------------------------


@pytest.mark.parametrize(
    ("query", "fragment"),
    [
        ("SELECT * FROM nope", "no such table: nope"),
        ("SELECT nope FROM item", "no such column: nope"),
        ("SELECT FROM item", "syntax error"),
    ],
)
def test_sql_errors_report_the_sqlite_message(
    toy_executor: SqlExecutor, query: str, fragment: str
) -> None:
    with pytest.raises(ExecError) as raised:
        toy_executor.execute(query)
    assert raised.value.code == ExecErrorCode.SQL_ERROR
    assert fragment in raised.value.message


# --- rendering ------------------------------------------------------------------------


def test_format_result() -> None:
    result = ExecResult(("id", "name", "price"), ((1, "a", 1.5), (2, None, None)), truncated=False)
    assert format_result(result) == "id | name | price\n1 | a | 1.5\n2 | NULL | NULL\n(2 rows)"


def test_format_single_row_and_truncation_notice() -> None:
    one = ExecResult(("n",), ((1,),), truncated=False)
    assert format_result(one).endswith("(1 row)")
    cut = ExecResult(("n",), ((1,), (2,)), truncated=True)
    assert format_result(cut).endswith("(showing the first 2 rows; the result has more rows)")


def test_format_keeps_each_row_on_one_line() -> None:
    result = ExecResult(("a\nb",), (("line1\nline2",), ("x" * 500,)), truncated=False)
    lines = format_result(result, max_cell_chars=10).split("\n")
    assert lines == ["a\\nb", "line1\\nlin…", "x" * 10 + "…", "(2 rows)"]


def test_result_to_dict_is_json_safe() -> None:
    result = ExecResult(("b", "n"), ((b"\x00\xff", None),), truncated=False, vm_steps=3000)
    assert result_to_dict(result) == {
        "columns": ["b", "n"],
        "rows": [["x'00ff'", None]],
        "truncated": False,
        "vm_steps": 3000,
    }
