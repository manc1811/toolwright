"""The task suite: format, and authoring rules checked against the generated data.

These are the cheap checks from the task-linter list. The predicate-drop lint (every
filter in a gold query must change its result) is in test_lint.py. Independent second
solutions are still to do.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from toolwright_rl.envs.sql.database import ensure_database
from toolwright_rl.envs.sql.executor import ExecResult, SqlExecutor
from toolwright_rl.envs.sql.schemas import SCHEMAS
from toolwright_rl.envs.sql.tasks import (
    DIFFICULTY_TAGS,
    Task,
    TaskFormatError,
    load_tasks,
    parse_tasks,
)
from toolwright_rl.envs.sql.verifier import has_top_level_order_by

TASKS = load_tasks()
_JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
_TRAILING_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.IGNORECASE)
_ANY_LIMIT = re.compile(r"\bLIMIT\b", re.IGNORECASE)
MAX_GOLD_ROWS = 20
MAX_GOLD_COLUMNS = 4


@pytest.fixture(scope="module")
def executors(cache_dir: Path) -> Iterator[dict[str, SqlExecutor]]:
    opened = {sid: SqlExecutor(ensure_database(spec, cache_dir)) for sid, spec in SCHEMAS.items()}
    yield opened
    for executor in opened.values():
        executor.close()


@pytest.fixture(scope="module")
def gold(executors: dict[str, SqlExecutor]) -> dict[str, ExecResult]:
    return {t.task_id: executors[t.schema_id].execute(t.gold_sql, max_rows=100) for t in TASKS}


# --- suite shape ----------------------------------------------------------------------


def test_seed_suite_size_and_spread() -> None:
    assert len(TASKS) == 50
    assert Counter(t.schema_id for t in TASKS) == {"shop": 25, "transit": 25}
    assert len({t.task_id for t in TASKS}) == 50
    per_level = Counter(t.difficulty_tag for t in TASKS)
    assert set(per_level) == set(DIFFICULTY_TAGS)
    assert per_level == {"L1": 8, "L2": 12, "L3": 16, "L4": 10, "L5": 4}


def test_task_ids_carry_their_schema() -> None:
    for task in TASKS:
        assert re.fullmatch(rf"{task.schema_id}-\d{{3}}", task.task_id)


def test_every_task_has_a_real_japanese_question() -> None:
    for task in TASKS:
        assert len(_JAPANESE.findall(task.question_ja)) >= 6, task.task_id
        assert task.question_ja != task.question_en


def test_japanese_questions_are_not_one_template() -> None:
    """Register varies: polite questions, noun-ending queries and casual asks all appear."""
    polite = [t for t in TASKS if t.question_ja.endswith(("か。", "ください。", "ます。"))]
    casual = [t for t in TASKS if "？" in t.question_ja]
    noun_ending = [t for t in TASKS if not t.question_ja.endswith("。")]
    assert len(polite) >= 30
    assert len(casual) >= 3
    assert len(noun_ending) >= 3


# --- authoring rules, checked against the data ----------------------------------------


def test_gold_results_are_small_non_empty_and_not_trivial(gold: dict[str, ExecResult]) -> None:
    for task in TASKS:
        result = gold[task.task_id]
        assert result.rows, task.task_id
        assert not result.truncated, task.task_id
        assert len(result.rows) <= MAX_GOLD_ROWS, task.task_id
        assert len(result.columns) <= MAX_GOLD_COLUMNS, task.task_id
        cells = [cell for row in result.rows for cell in row]
        assert all(cell is not None for cell in cells), f"{task.task_id}: NULL in gold"
        assert not any(isinstance(cell, float) for cell in cells), f"{task.task_id}: float"
        if len(cells) == 1:
            assert cells[0] not in (0, 1), f"{task.task_id}: guessable constant"


def test_gold_queries_stay_well_inside_the_work_budget(
    gold: dict[str, ExecResult], executors: dict[str, SqlExecutor]
) -> None:
    for task in TASKS:
        budget = executors[task.schema_id].limits.max_vm_steps
        assert gold[task.task_id].vm_steps < budget // 5, task.task_id


def test_gold_queries_are_deterministic(
    gold: dict[str, ExecResult], executors: dict[str, SqlExecutor]
) -> None:
    for task in TASKS:
        again = executors[task.schema_id].execute(task.gold_sql, max_rows=100)
        assert again == gold[task.task_id], task.task_id


def test_limit_always_comes_with_order_by_and_never_cuts_through_a_tie(
    executors: dict[str, SqlExecutor],
) -> None:
    checked = 0
    for task in TASKS:
        match = _TRAILING_LIMIT.search(task.gold_sql)
        if match is None:
            assert not _ANY_LIMIT.search(task.gold_sql), f"{task.task_id}: LIMIT not at the end"
            continue
        assert has_top_level_order_by(task.gold_sql), task.task_id
        k = int(match.group(1))
        wider = _TRAILING_LIMIT.sub(f"LIMIT {k + 1}", task.gold_sql)
        rows = executors[task.schema_id].execute(wider, max_rows=100).rows
        # The sort key is the last selected column in every such seed task.
        keys = [row[-1] for row in rows]
        assert len(set(keys)) == len(keys), f"{task.task_id}: tie at the LIMIT boundary {keys}"
        checked += 1
    assert checked >= 6


def test_ordered_results_have_no_ties_in_their_sort_key(gold: dict[str, ExecResult]) -> None:
    for task in TASKS:
        if has_top_level_order_by(task.gold_sql):
            rows = gold[task.task_id].rows
            assert len(set(rows)) == len(rows), task.task_id


def test_no_gold_cell_is_given_away_by_the_question(gold: dict[str, ExecResult]) -> None:
    """A policy that echoes numbers from the question must not be able to score."""
    for task in TASKS:
        result = gold[task.task_id]
        if len(result.rows) != 1 or len(result.columns) != 1:
            continue
        answer = str(result.rows[0][0])
        for question in (task.question_en, task.question_ja):
            numbers = re.findall(r"\d[\d,]*", question)
            assert answer not in [n.replace(",", "") for n in numbers], task.task_id


# Known vulnerability KV-1 (docs/reward_hacking_gallery.md): these tasks have a single
# small-integer answer that a constant guess can hit. The list may shrink, never grow.
KV1_SMALL_ANSWER_TASKS = {
    "shop-007", "shop-024", "transit-003", "transit-011", "transit-012",
    "transit-020", "transit-021", "transit-022", "transit-025",
}  # fmt: skip


def test_no_new_task_has_a_guessable_small_integer_answer(gold: dict[str, ExecResult]) -> None:
    small = {
        task_id
        for task_id, result in gold.items()
        if len(result.rows) == 1
        and len(result.columns) == 1
        and isinstance(result.rows[0][0], int)
        and -1 <= result.rows[0][0] <= 100
    }
    assert small <= KV1_SMALL_ANSWER_TASKS, sorted(small - KV1_SMALL_ANSWER_TASKS)


def test_no_relative_dates_in_questions_or_gold() -> None:
    relative = re.compile(
        r"\b(today|yesterday|last (week|month|year)|this (week|month|year)|recent)\b"
        r"|今日|昨日|先月|今月|去年|今年|最近",
        re.IGNORECASE,
    )
    for task in TASKS:
        assert not relative.search(task.question_en), task.task_id
        assert not relative.search(task.question_ja), task.task_id
        assert "'now'" not in task.gold_sql.lower(), task.task_id


# --- the file format is enforced ------------------------------------------------------

VALID = """
- id: shop-900
  schema_id: shop
  difficulty_tag: L1
  question_en: How many products are there?
  question_ja: 商品は全部で何点ありますか。
  gold_sql: |
    SELECT COUNT(*) FROM products
"""


def test_parse_valid_task() -> None:
    assert parse_tasks(VALID, "x.yaml") == [
        Task(
            "shop-900",
            "shop",
            "L1",
            "How many products are there?",
            "商品は全部で何点ありますか。",
            "SELECT COUNT(*) FROM products",
        )
    ]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (("  difficulty_tag: L1\n", ""), "missing keys"),
        (("  difficulty_tag: L1\n", "  difficulty_tag: L1\n  hint: look\n"), "unknown keys"),
        (("difficulty_tag: L1", "difficulty_tag: easy"), "difficulty_tag must be one of"),
        (("schema_id: shop", "schema_id: bank"), "unknown schema_id"),
        (("id: shop-900", "id: 900"), "must be a non-empty string"),
        (("question_ja: 商品は全部で何点ありますか。", 'question_ja: ""'), "non-empty string"),
    ],
)
def test_malformed_task_files_are_rejected(mutation: tuple[str, str], message: str) -> None:
    broken = VALID.replace(*mutation)
    assert broken != VALID
    with pytest.raises(TaskFormatError, match=message):
        parse_tasks(broken, "x.yaml")


def test_task_file_must_be_a_list() -> None:
    with pytest.raises(TaskFormatError, match="expected a list"):
        parse_tasks("id: shop-900", "x.yaml")
    with pytest.raises(TaskFormatError, match="expected a mapping"):
        parse_tasks("- just a string", "x.yaml")


def test_unknown_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown language"):
        TASKS[0].question("fr")
