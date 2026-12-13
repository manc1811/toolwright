"""Property-based tests of the verifier's comparator (Hypothesis).

Every test calls the comparator in the (gold, answer) direction. The rules are
gold-driven (float tolerance and date renderings depend on the gold cell), so the
comparator is deliberately not symmetric and no test asserts symmetry.

Metamorphic negatives: an edit that changes the meaning of a result must break the match.
Metamorphic positives: an edit that does not change the meaning must keep it.
Totality: the comparator never raises, whatever it is handed.
"""

from __future__ import annotations

import json
import unicodedata
from typing import Any

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from toolwright_rl.envs.sql import verifier
from toolwright_rl.envs.sql.verifier import cell_equal, compare_rows

# Cells as SQLite returns them. Text avoids canonical-number and ISO-date shapes so a
# "different value" edit really is different under the rules.
plain_text = st.text(
    alphabet=st.characters(categories=("L", "N", "P", "Zs"), exclude_characters="\x00"),
    min_size=1,
    max_size=12,
).filter(lambda s: verifier._as_number(s) is None and not verifier._is_date_cell(s))
ints = st.integers(min_value=-(2**62), max_value=2**62)
sqlite_cells = st.one_of(st.none(), ints, plain_text)


def rows_of(width: int, min_size: int = 1) -> st.SearchStrategy[tuple[tuple[Any, ...], ...]]:
    row = st.tuples(*[sqlite_cells] * width)
    return st.lists(row, min_size=min_size, max_size=10).map(tuple)


widths = st.integers(min_value=1, max_value=4)


@st.composite
def results(draw: st.DrawFn, min_size: int = 1) -> tuple[tuple[Any, ...], ...]:
    return draw(rows_of(draw(widths), min_size=min_size))


def _distinct_cell(cell: Any) -> Any:
    """A cell that the rules treat as different from ``cell``."""
    if cell is None:
        return 7
    if isinstance(cell, int):
        return cell + 1
    return cell + "x"


@given(results(), st.booleans())
def test_reflexive(gold: tuple, order_sensitive: bool) -> None:
    assert compare_rows(gold, gold, order_sensitive=order_sensitive) == "match"


# --- metamorphic negatives ----------------------------------------------------------


@given(results(), st.data(), st.booleans())
def test_changing_one_cell_breaks_the_match(
    gold: tuple, data: st.DataObject, ordered: bool
) -> None:
    r = data.draw(st.integers(0, len(gold) - 1))
    c = data.draw(st.integers(0, len(gold[0]) - 1))
    row = list(gold[r])
    row[c] = _distinct_cell(row[c])
    edited = (*gold[:r], tuple(row), *gold[r + 1 :])
    # The edited row must not coincide with some other gold row (then it is a duplicate
    # shift, which breaks the multiset anyway, but keep the claim exact).
    assert compare_rows(gold, edited, order_sensitive=ordered) != "match"


@given(results(), st.data(), st.booleans())
def test_adding_or_duplicating_a_row_breaks_the_match(
    gold: tuple, data: st.DataObject, ordered: bool
) -> None:
    extra = data.draw(st.sampled_from(gold)) if data.draw(st.booleans()) else gold[0]
    assert compare_rows(gold, (*gold, extra), order_sensitive=ordered) != "match"


@given(results(), st.booleans())
def test_removing_a_row_breaks_the_match(gold: tuple, ordered: bool) -> None:
    assert compare_rows(gold, gold[1:], order_sensitive=ordered) != "match"


@given(results(), st.booleans())
def test_adding_a_column_breaks_the_match(gold: tuple, ordered: bool) -> None:
    wider = tuple((*row, 1) for row in gold)
    assert compare_rows(gold, wider, order_sensitive=ordered) != "match"


@given(st.lists(st.tuples(ints, ints), min_size=1, max_size=8), st.booleans())
def test_swapping_two_same_typed_columns_breaks_the_match(rows: list, ordered: bool) -> None:
    assume(any(a != b for a, b in rows))
    gold = tuple(rows)
    swapped = tuple((b, a) for a, b in rows)
    assume(sorted(gold) != sorted(swapped))  # a symmetric relation has nothing to detect
    assert compare_rows(gold, swapped, order_sensitive=ordered) != "match"


# --- metamorphic positives ----------------------------------------------------------


@given(results(), st.randoms(use_true_random=False))
def test_permuting_rows_keeps_an_unordered_match(gold: tuple, rnd: Any) -> None:
    shuffled = list(gold)
    rnd.shuffle(shuffled)
    assert compare_rows(gold, tuple(shuffled), order_sensitive=False) == "match"


@given(results())
def test_nfkc_equivalent_rewrites_keep_the_match(gold: tuple) -> None:
    def widen(cell: Any) -> Any:
        if isinstance(cell, str):
            # Full-width forms of ASCII letters and digits are NFKC-equivalent.
            return "".join(chr(ord(ch) + 0xFEE0) if "!" <= ch <= "~" else ch for ch in cell)
        return cell

    rewritten = tuple(tuple(widen(c) for c in row) for row in gold)
    assume(
        all(
            unicodedata.normalize("NFKC", str(c)) == unicodedata.normalize("NFKC", str(w))
            for row, new in zip(gold, rewritten, strict=True)
            for c, w in zip(row, new, strict=True)
        )
    )
    assert compare_rows(gold, rewritten, order_sensitive=False) == "match"


@given(results())
def test_numbers_as_text_or_float_keep_the_match(gold: tuple) -> None:
    def retype(cell: Any) -> Any:
        if isinstance(cell, int) and not isinstance(cell, bool):
            return str(cell) if cell % 2 else float(cell) if abs(cell) < 2**53 else cell
        return cell

    retyped = tuple(tuple(retype(c) for c in row) for row in gold)
    assert compare_rows(gold, retyped, order_sensitive=True) == "match"


@given(st.lists(st.floats(-1e6, 1e6, allow_nan=False), min_size=1, max_size=8))
def test_float_gold_tolerates_rounding_noise(values: list[float]) -> None:
    gold = tuple((v,) for v in values)
    noisy = tuple((v + v * 1e-12,) for v in values)
    assert compare_rows(gold, noisy, order_sensitive=True) == "match"


@given(st.integers(min_value=-(10**6), max_value=10**6))
def test_integer_gold_has_no_tolerance(n: int) -> None:
    assert not cell_equal(n, n + 1e-6)
    assert not cell_equal(n, float(n) + 0.5)


# --- totality -----------------------------------------------------------------------

json_values = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(allow_nan=False, allow_infinity=False),
        st.text(max_size=10),
    ),
    lambda children: (
        st.lists(children, max_size=4) | st.dictionaries(st.text(max_size=3), children, max_size=3)
    ),
    max_leaves=12,
)


@given(st.one_of(st.text(max_size=300), json_values.map(json.dumps)), results())
@settings(max_examples=300)
def test_value_answers_never_crash_the_verifier(text: str, gold: tuple) -> None:
    shape = (len(gold), len(gold[0]))
    try:
        rows = verifier.parse_value_answer(text, shape)
    except verifier.ValueParseError:
        return
    if all(len(row) == shape[1] for row in rows):
        assert compare_rows(gold, rows, order_sensitive=False) in (
            "match",
            "rows_differ",
            "row_count_differs",
            "column_count_differs",
        )


@given(
    st.one_of(sqlite_cells, st.floats(), st.booleans(), st.binary(max_size=3)),
    st.one_of(sqlite_cells, st.floats(), st.booleans(), st.binary(max_size=3), st.text()),
)
def test_cell_comparison_is_total(gold: Any, answer: Any) -> None:
    assert isinstance(cell_equal(gold, answer), bool)


# --- no question-blind answer matches a non-trivial gold ----------------------------

NULL_VALUE_ANSWERS = ["0", "1", "null", "true", "false", "[]", "[[]]", '""', "[0]", "-1", "NaN"]


@given(rows_of(1).filter(lambda g: all(c not in (None, 0, 1, -1) for row in g for c in row)))
def test_constant_answers_do_not_match_non_trivial_golds(gold: tuple) -> None:
    assume(not (len(gold) == 1 and gold[0][0] == ""))
    for text in NULL_VALUE_ANSWERS:
        try:
            rows = verifier.parse_value_answer(text, (len(gold), 1))
        except verifier.ValueParseError:
            continue
        if all(len(row) == 1 for row in rows):
            assert compare_rows(gold, rows, order_sensitive=False) != "match", text
