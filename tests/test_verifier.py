"""The Phase-1 placeholder verifier: strict rules, stated explicitly.

Phase 2 replaces the comparison rules and adds the full property-test suite and the
hand audit. These tests pin what the placeholder does so nothing changes by accident.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolgym.envs.sql import verifier
from toolgym.envs.sql.executor import ExecResult, SqlExecutor
from toolgym.envs.sql.verifier import compare_results, has_top_level_order_by, is_sql_answer, verify


def result(*rows: tuple, columns: int | None = None) -> ExecResult:
    width = columns if columns is not None else (len(rows[0]) if rows else 1)
    return ExecResult(tuple(f"c{i}" for i in range(width)), tuple(rows), truncated=False)


def test_placeholder_is_marked_unaudited() -> None:
    assert verifier.AUDIT_STATUS == "unaudited"


# --- order sensitivity ----------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a FROM t ORDER BY a",
        "select a from t order   by a desc limit 3",
        "SELECT a FROM t\nORDER\nBY a",
        "WITH x AS (SELECT 1) SELECT a FROM t ORDER BY a",
        "SELECT a FROM t UNION SELECT b FROM u ORDER BY 1",
        "SELECT a FROM (SELECT a FROM t ORDER BY a) ORDER BY a DESC",
    ],
)
def test_top_level_order_by_detected(sql: str) -> None:
    assert has_top_level_order_by(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a FROM t",
        "SELECT a FROM (SELECT a FROM t ORDER BY a LIMIT 3)",
        "WITH x AS (SELECT a FROM t ORDER BY a) SELECT * FROM x",
        "SELECT a, row_number() OVER (ORDER BY a) FROM t",
        "SELECT a FROM t WHERE b = 'ORDER BY'",
        "SELECT a FROM t -- ORDER BY a",
        "SELECT a FROM t /* ORDER BY a */",
        'SELECT "ORDER BY" FROM t',
        "SELECT [ORDER BY] FROM t",
        "SELECT a FROM t WHERE b = 'it''s ORDER BY'",
        "SELECT group_concat(a ORDER BY a) FROM t",
        "SELECT reorder_by FROM t",
    ],
)
def test_order_by_elsewhere_is_ignored(sql: str) -> None:
    assert not has_top_level_order_by(sql)


@given(st.text(max_size=200))
def test_order_by_detection_never_crashes(sql: str) -> None:
    assert isinstance(has_top_level_order_by(sql), bool)


# --- sql vs value ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer", ["SELECT 1", "select 1", "  WITH x AS (SELECT 1) SELECT * FROM x", "-- c\nSELECT 1"]
)
def test_sql_answers(answer: str) -> None:
    assert is_sql_answer(answer)


@pytest.mark.parametrize("answer", ["347", "大阪府", "", "selection", "(SELECT 1)", "The answer"])
def test_value_answers(answer: str) -> None:
    assert not is_sql_answer(answer)


# --- result comparison ----------------------------------------------------------------


def test_reflexive() -> None:
    gold = result((1, "a"), (2, "b"))
    assert compare_results(gold, gold, order_sensitive=True) == "match"
    assert compare_results(gold, gold, order_sensitive=False) == "match"


def test_row_order_matters_only_when_order_sensitive() -> None:
    gold, shuffled = result((1,), (2,), (3,)), result((3,), (1,), (2,))
    assert compare_results(gold, shuffled, order_sensitive=False) == "match"
    assert compare_results(gold, shuffled, order_sensitive=True) == "rows_differ"


def test_duplicates_count() -> None:
    gold, deduplicated = result((1,), (1,), (2,)), result((1,), (2,))
    assert compare_results(gold, deduplicated, order_sensitive=False) == "rows_differ"
    assert compare_results(deduplicated, gold, order_sensitive=False) == "rows_differ"


def test_supersets_and_subsets_do_not_match() -> None:
    gold = result((1,), (2,))
    assert compare_results(gold, result((1,), (2,), (3,)), order_sensitive=False) == "rows_differ"
    assert compare_results(gold, result((1,)), order_sensitive=False) == "rows_differ"


def test_column_count_and_column_order_must_match() -> None:
    gold = result((1, "a"))
    assert compare_results(gold, result((1,)), order_sensitive=False) == "column_count_differs"
    assert (
        compare_results(gold, result((1, "a", 0)), order_sensitive=False) == "column_count_differs"
    )
    assert compare_results(gold, result(("a", 1)), order_sensitive=False) == "rows_differ"


def test_column_names_are_ignored() -> None:
    gold = ExecResult(("n",), ((5,),), truncated=False)
    answer = ExecResult(("COUNT(*)",), ((5,),), truncated=False)
    assert compare_results(gold, answer, order_sensitive=False) == "match"


def test_cell_equality_rules() -> None:
    def same(a: object, b: object) -> bool:
        return compare_results(result((a,)), result((b,)), order_sensitive=False) == "match"

    assert same(None, None)
    assert same(1, 1.0)
    assert not same(1, "1")
    assert not same(None, 0)
    assert not same(None, "")
    assert not same("a", "A")
    assert not same(1.0, 1.0000001)


def test_empty_never_matches_non_empty() -> None:
    assert compare_results(result((1,)), result(columns=1), order_sensitive=False) == "rows_differ"


rows_strategy = st.lists(
    st.tuples(st.one_of(st.none(), st.integers(-5, 5), st.sampled_from(["a", "b", "東京"]))),
    max_size=8,
)


@given(rows_strategy)
def test_property_reflexive(rows: list[tuple]) -> None:
    gold = result(*rows, columns=1)
    for order_sensitive in (True, False):
        assert compare_results(gold, gold, order_sensitive=order_sensitive) == "match"


@given(rows_strategy, st.randoms(use_true_random=False))
def test_property_permutation_invariance_when_unordered(rows: list[tuple], rnd) -> None:
    shuffled = list(rows)
    rnd.shuffle(shuffled)
    verdict = compare_results(
        result(*rows, columns=1), result(*shuffled, columns=1), order_sensitive=False
    )
    assert verdict == "match"


@given(rows_strategy.filter(bool))
def test_property_duplicating_a_row_breaks_the_match(rows: list[tuple]) -> None:
    gold = result(*rows, columns=1)
    padded = result(*rows, rows[0], columns=1)
    assert compare_results(gold, padded, order_sensitive=False) == "rows_differ"


# --- verify(), against a real database ------------------------------------------------


def check(executor: SqlExecutor, answer: str, gold_sql: str) -> verifier.Verdict:
    gold = executor.execute(gold_sql, max_rows=100)
    return verify(
        answer, gold_sql=gold_sql, gold_result=gold, executor=executor, max_answer_rows=100
    )


def test_sql_answer_equivalent_query_matches(toy_executor: SqlExecutor) -> None:
    verdict = check(
        toy_executor,
        "SELECT COUNT(id) AS n FROM item WHERE price IS NOT NULL",
        "SELECT COUNT(*) FROM item WHERE price IS NOT NULL",
    )
    assert verdict.correct
    assert (verdict.mode, verdict.reason, verdict.order_sensitive) == ("sql", "match", False)


def test_sql_answer_in_wrong_order_fails_only_when_gold_is_ordered(
    toy_executor: SqlExecutor,
) -> None:
    ascending = "SELECT id FROM item WHERE id <= 3 ORDER BY id"
    descending = "SELECT id FROM item WHERE id <= 3 ORDER BY id DESC"
    unordered = "SELECT id FROM item WHERE id <= 3"
    assert not check(toy_executor, descending, ascending).correct
    assert check(toy_executor, descending, unordered).correct


def test_failing_or_oversized_answer_query_is_wrong(toy_executor: SqlExecutor) -> None:
    gold = "SELECT COUNT(*) FROM item"
    assert check(toy_executor, "SELECT nope FROM item", gold).reason == "answer_error:sql_error"
    assert check(toy_executor, "SELECT 1; SELECT 2", gold).reason == (
        "answer_error:multiple_statements"
    )
    assert check(toy_executor, "SELECT id FROM item", gold).reason == "answer_too_large"


def test_value_answer_rules(toy_executor: SqlExecutor) -> None:
    gold = "SELECT COUNT(*) FROM item"  # 500
    assert check(toy_executor, "500", gold).correct
    assert check(toy_executor, "  500\n", gold).correct
    for wrong in ("501", "500.0", "500 items", "five hundred", "0500", "5e2", "'500'"):
        verdict = check(toy_executor, wrong, gold)
        assert (verdict.correct, verdict.reason, verdict.mode) == (False, "value_differs", "value")


def test_value_answer_needs_a_single_cell_gold(toy_executor: SqlExecutor) -> None:
    verdict = check(toy_executor, "1", "SELECT id FROM item WHERE id <= 2")
    assert (verdict.correct, verdict.reason) == (False, "value_needs_single_cell")
    verdict = check(toy_executor, "1", "SELECT id, name FROM item WHERE id = 1")
    assert (verdict.correct, verdict.reason) == (False, "value_needs_single_cell")


def test_text_and_null_value_answers(toy_executor: SqlExecutor) -> None:
    assert check(toy_executor, "item-7", "SELECT name FROM item WHERE id = 7").correct
    assert not check(toy_executor, "Item-7", "SELECT name FROM item WHERE id = 7").correct
    assert check(toy_executor, "10.5", "SELECT price FROM item WHERE id = 7 + 0").correct is False
    assert check(toy_executor, "1.5", "SELECT price FROM item WHERE id = 1").correct


@pytest.mark.parametrize("answer", ["", "   ", "\n"])
def test_empty_answer_is_always_wrong(toy_executor: SqlExecutor, answer: str) -> None:
    verdict = check(toy_executor, answer, "SELECT COUNT(*) FROM item")
    assert (verdict.correct, verdict.reason) == (False, "empty_answer")
