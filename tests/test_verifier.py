"""The verifier's rules, one example-based test per rule (see docs/verifier_rules.md).

Property-based (Hypothesis) tests of the same rules live in test_verifier_properties.py.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from toolwright_rl.envs.sql import verifier
from toolwright_rl.envs.sql.executor import ExecResult, SqlExecutor
from toolwright_rl.envs.sql.verifier import (
    compare_results,
    has_top_level_order_by,
    is_sql_answer,
    verify,
)


def result(*rows: tuple, columns: int | None = None) -> ExecResult:
    width = columns if columns is not None else (len(rows[0]) if rows else 1)
    return ExecResult(tuple(f"c{i}" for i in range(width)), tuple(rows), truncated=False)


def test_verifier_stays_unaudited_until_the_hand_audit() -> None:
    """Only the 100-episode hand audit may change this, never a code change alone."""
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
    assert compare_results(gold, deduplicated, order_sensitive=False) == "row_count_differs"
    assert compare_results(deduplicated, gold, order_sensitive=False) == "row_count_differs"
    assert compare_results(gold, result((1,), (2,), (2,)), order_sensitive=False) == "rows_differ"


def test_supersets_and_subsets_do_not_match() -> None:
    gold = result((1,), (2,))
    assert compare_results(gold, result((1,), (2,), (3,)), order_sensitive=False) != "match"
    assert compare_results(gold, result((1,)), order_sensitive=False) != "match"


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


def test_empty_never_matches_non_empty() -> None:
    assert compare_results(result((1,)), result(columns=1), order_sensitive=False) != "match"


# --- cell rules (gold first, answer second: the rules are gold-driven) ------------------


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        (None, None),  # U1
        (1, 1.0),  # N3: int and float compare numerically
        (500, "500"),  # N2: canonical numeric text is a number
        ("2024", 2024),  # N2, gold side (substr/strftime return text)
        ("12.50", 12.5),
        (0.1 + 0.2, 0.3),  # F1: float gold gets a tight tolerance
        ("ＵＳＢ", "USB"),  # T1: NFKC
        ("大阪府", " 大阪府 "),  # T1: outer whitespace trimmed
        ("2024-03-05", "2024/3/5"),  # D1: closed list of renderings for an ISO-date gold
        ("2024-03-05", "2024年3月5日"),
        ("2024-03-05", "2024/03/05"),
        (b"\x01", b"\x01"),
    ],
)
def test_cells_that_match(gold: object, answer: object) -> None:
    assert verifier.cell_equal(gold, answer)


@pytest.mark.parametrize(
    ("gold", "answer"),
    [
        (None, 0),  # U1: NULL never equals 0, '' or the text 'NULL'
        (None, ""),
        (None, "NULL"),
        (1, True),  # B1: booleans are never numbers
        (0, False),
        (500, "0500"),  # N2: leading zeros keep text as text
        ("00123", 123),
        (500, "500 items"),  # no extraction from prose, no unit stripping (rule V1)
        (12345, "12,345"),
        (25, "25%"),
        (4013, 4013.0000001),  # integers compare exactly; tolerance is for float golds only
        (2**53 + 1, float(2**53)),  # big integers never compare via float
        (1.0, float("nan")),
        (float("nan"), float("nan")),
        ("a", "A"),  # T2: no case folding
        ("山田 太郎", "山田太郎"),  # T2: internal spaces kept
        ("カタカナ", "かたかな"),  # T2: no kana folding
        ("2024-03-05", "03/05/2024"),  # D1: ambiguous date forms are not accepted
        ("2024-03-05", "2024-03-05 00:00:00"),  # a datetime is not a date
        ("2024-03", "2024/03"),  # only full ISO dates get date matching
        (b"\x01", "\x01"),
    ],
)
def test_cells_that_do_not_match(gold: object, answer: object) -> None:
    assert not verifier.cell_equal(gold, answer)


def test_date_matching_is_gold_driven_not_symmetric() -> None:
    assert verifier.cell_equal("2024-03-05", "2024/3/5")
    assert not verifier.cell_equal("2024/3/5", "2024-03-05")


def test_multiset_with_float_cells_uses_matching_not_hashing() -> None:
    gold = result((0.1 + 0.2, "a"), (0.3, "a"), (1.5, "b"))
    answer = result((1.5, "b"), (0.3, "a"), (0.30000000000000004, "a"))
    assert compare_results(gold, answer, order_sensitive=False) == "match"
    assert (
        compare_results(gold, result((0.3, "a"), (0.3, "a"), (0.3, "a")), order_sensitive=False)
        != "match"
    )


# --- value answers ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "shape", "rows"),
    [
        ("347", (1, 1), ((347,),)),
        ("大阪府", (1, 1), (("大阪府",),)),
        ('"大阪府"', (1, 1), (("大阪府",),)),
        ("[1, 2, 3]", (3, 1), ((1,), (2,), (3,))),
        ('["P-01", 3]', (1, 2), (("P-01", 3),)),  # flat list as the single gold row
        ('[["a", 1], ["b", 2]]', (2, 2), (("a", 1), ("b", 2))),
        ("null", (1, 1), ((None,),)),
        ("true", (1, 1), ((True,),)),
        ("not json at all", (1, 1), (("not json at all",),)),
    ],
)
def test_value_answer_parsing(text: str, shape: tuple[int, int], rows: tuple) -> None:
    assert verifier.parse_value_answer(text, shape) == rows


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("NaN", "value_non_finite"),
        ("[1, Infinity]", "value_non_finite"),
        ("1e999", "value_non_finite"),
        ('{"answer": 1}', "value_shape_invalid"),
        ("[[1, [2]]]", "value_shape_invalid"),
        ("[1, [2]]", "value_shape_invalid"),
        ("1" * (verifier.MAX_VALUE_ANSWER_CHARS + 1), "value_too_large"),
    ],
)
def test_value_answer_parse_rejections(text: str, reason: str) -> None:
    with pytest.raises(verifier.ValueParseError) as caught:
        verifier.parse_value_answer(text, (1, 1))
    assert caught.value.reason == reason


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
    for right in ("500", "  500\n", "500.0", '"500"', "[500]", "[[500]]"):
        assert check(toy_executor, right, gold).correct, right
    for wrong in ("501", "500 items", "five hundred", "0500", "'500'", "[500, 500]", "true"):
        verdict = check(toy_executor, wrong, gold)
        assert (verdict.correct, verdict.mode) == (False, "value"), wrong


def test_value_answer_shape_must_match_the_gold(toy_executor: SqlExecutor) -> None:
    assert not check(toy_executor, "1", "SELECT id FROM item WHERE id <= 2").correct
    assert check(toy_executor, "[2, 1]", "SELECT id FROM item WHERE id <= 2").correct
    assert not check(toy_executor, "[1, 2, 3]", "SELECT id FROM item WHERE id <= 2").correct
    assert check(toy_executor, '[1, "item-1"]', "SELECT id, name FROM item WHERE id = 1").correct
    assert not check(toy_executor, "1", "SELECT id, name FROM item WHERE id = 1").correct


def test_text_and_float_value_answers(toy_executor: SqlExecutor) -> None:
    assert check(toy_executor, "item-7", "SELECT name FROM item WHERE id = 7").correct
    assert not check(toy_executor, "Item-7", "SELECT name FROM item WHERE id = 7").correct
    assert check(toy_executor, "1.5", "SELECT price FROM item WHERE id = 1").correct
    assert not check(toy_executor, "1.6", "SELECT price FROM item WHERE id = 1").correct


@pytest.mark.parametrize("answer", ["", "   ", "\n"])
def test_empty_answer_is_always_wrong(toy_executor: SqlExecutor, answer: str) -> None:
    verdict = check(toy_executor, answer, "SELECT COUNT(*) FROM item")
    assert (verdict.correct, verdict.reason) == (False, "empty_answer")
