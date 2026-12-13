"""The predicate-drop lint: every filter in every gold query must change the result.

A filter that does no work on the data lets a model ignore part of the question and
still be rewarded. On 2026-10-22 this lint found seven such filters in the seed tasks
(every upper date bound at the end of the data, plus a lower bound made redundant by
order growth); the tasks were rewritten and this test now keeps the suite clean.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from toolwright_rl.envs.sql.database import ensure_database
from toolwright_rl.envs.sql.executor import SqlExecutor
from toolwright_rl.envs.sql.lint import drop_predicate, find_predicates, predicate_drop_lint
from toolwright_rl.envs.sql.schemas import SCHEMAS
from toolwright_rl.envs.sql.tasks import load_tasks


def texts(sql: str) -> list[tuple[str, str]]:
    return [(p.clause, p.text) for p in find_predicates(sql)]


def test_splits_where_on_top_level_and() -> None:
    assert texts("SELECT a FROM t WHERE x = 1 AND y > 2 GROUP BY a") == [
        ("WHERE", "x = 1"),
        ("WHERE", "y > 2"),
    ]


def test_between_keeps_its_and() -> None:
    assert texts("SELECT a FROM t WHERE x BETWEEN 1 AND 5 AND y = 2") == [
        ("WHERE", "x BETWEEN 1 AND 5"),
        ("WHERE", "y = 2"),
    ]


def test_and_inside_quotes_comments_and_parentheses_is_not_a_split() -> None:
    sql = "SELECT a FROM t WHERE name = 'A AND B' /* AND */ AND (p = 1 AND q = 2)"
    assert texts(sql) == [("WHERE", "name = 'A AND B' /* AND */"), ("WHERE", "(p = 1 AND q = 2)")]


def test_join_conditions_and_having_and_subqueries_are_found() -> None:
    sql = (
        "SELECT a.k, COUNT(*) FROM a JOIN b ON b.k = a.k "
        "WHERE a.v IN (SELECT v FROM c WHERE c.flag = 1) "
        "GROUP BY a.k HAVING COUNT(*) > 3 ORDER BY 2"
    )
    assert texts(sql) == [
        ("ON", "b.k = a.k"),
        ("WHERE", "a.v IN (SELECT v FROM c WHERE c.flag = 1)"),
        ("WHERE", "c.flag = 1"),
        ("HAVING", "COUNT(*) > 3"),
    ]


def test_drop_replaces_exactly_one_predicate() -> None:
    sql = "SELECT a FROM t WHERE x = 1 AND y = 2"
    first = find_predicates(sql)[0]
    assert drop_predicate(sql, first) == "SELECT a FROM t WHERE 1=1 AND y = 2"


def test_lint_flags_a_filter_that_does_no_work(toy_executor: SqlExecutor) -> None:
    # Every toy item is named "item-N", so the second filter is dead. (A filter such as
    # "price < 10000" is NOT dead: it also drops the rows whose price is NULL.)
    outcomes = predicate_drop_lint(
        "SELECT COUNT(*) FROM item WHERE id <= 100 AND name LIKE 'item-%'", toy_executor
    )
    assert [r.outcome for r in outcomes] == ["matters", "redundant"]
    nulls = predicate_drop_lint("SELECT COUNT(*) FROM item WHERE price < 10000", toy_executor)
    assert [r.outcome for r in nulls] == ["matters"]


@pytest.fixture(scope="module")
def executors(cache_dir: Path) -> Iterator[dict[str, SqlExecutor]]:
    opened = {sid: SqlExecutor(ensure_database(spec, cache_dir)) for sid, spec in SCHEMAS.items()}
    yield opened
    for executor in opened.values():
        executor.close()


def test_every_filter_in_every_gold_query_matters(executors: dict[str, SqlExecutor]) -> None:
    problems = [
        (task.task_id, result.outcome, result.predicate.text)
        for task in load_tasks()
        for result in predicate_drop_lint(task.gold_sql, executors[task.schema_id])
        if result.outcome != "matters"
    ]
    assert not problems
