"""Task linting: checks that a gold query actually depends on everything the question says.

The main check here is the **predicate-drop lint**. For each condition in a gold query's
WHERE, HAVING or JOIN ... ON clauses, the condition is replaced by ``1=1`` and the query
is run again. If the result is unchanged, that condition does no work on this data: a
model could ignore that part of the question and still be rewarded. Such a task is a
reward leak and must be rewritten (or the data changed so the condition matters).

The scanner is deliberately small. It understands quotes, comments, parentheses and
``BETWEEN x AND y``; that is enough for the task suite's SQL. A query it cannot mutate
cleanly produces an error on execution and is reported as inconclusive, never as clean.
One error is conclusive: a mutant that exhausts the work budget (typically a join whose
ON condition was dropped, turning it into a cross join) can never be rewarded, because
an answer query that errors is always wrong. Its condition therefore ``matters``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from toolwright_rl.envs.sql.executor import ExecError, ExecErrorCode, ExecResult, SqlExecutor
from toolwright_rl.envs.sql.verifier import compare_results, has_top_level_order_by

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CLAUSE_START = {"WHERE", "HAVING", "ON"}
_CLAUSE_END = {
    "GROUP", "ORDER", "HAVING", "LIMIT", "UNION", "EXCEPT", "INTERSECT", "WINDOW",
    "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "CROSS", "FULL", "NATURAL", "ON", "USING",
}  # fmt: skip


@dataclass(frozen=True)
class Predicate:
    clause: str
    """``WHERE``, ``HAVING`` or ``ON``."""
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DropResult:
    predicate: Predicate
    outcome: str
    """``matters`` (result changed), ``redundant`` (result unchanged) or ``inconclusive``."""


def _mask(sql: str) -> str:
    """``sql`` with quoted spans and comments replaced by spaces, positions preserved."""
    out = list(sql)
    i, n = 0, len(sql)
    closers = {"'": "'", '"': '"', "`": "`", "[": "]"}
    while i < n:
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            end = n if end == -1 else end
            out[i:end] = " " * (end - i)
            i = end
        elif sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            end = n if end == -1 else end + 2
            out[i:end] = " " * (end - i)
            i = end
        elif sql[i] in closers:
            closer, j = closers[sql[i]], i + 1
            while j < n:
                if sql[j] == closer:
                    if closer != "]" and sql.startswith(closer * 2, j):
                        j += 2
                        continue
                    break
                j += 1
            end = min(j + 1, n)
            # Keep the quotes themselves visible to nothing: the span is opaque.
            out[i:end] = " " * (end - i)
            i = end
        else:
            i += 1
    return "".join(out)


def find_predicates(sql: str) -> list[Predicate]:
    """Every AND-separated condition of every WHERE, HAVING and ON clause in ``sql``."""
    masked = _mask(sql)
    depth_at: list[int] = []
    depth = 0
    for ch in masked:
        if ch == "(":
            depth += 1
        depth_at.append(depth)
        if ch == ")":
            depth -= 1
    words = [
        (m.start(), m.end(), m.group(0).upper(), depth_at[m.start()])
        for m in _WORD.finditer(masked)
    ]

    predicates: list[Predicate] = []
    for index, (_, word_end, word, word_depth) in enumerate(words):
        if word not in _CLAUSE_START:
            continue
        # The clause runs until a clause-ending keyword at the same depth, a closing
        # parenthesis that leaves this depth, or the end of the query.
        clause_end = len(sql)
        for start, _, other, other_depth in words[index + 1 :]:
            if other_depth == word_depth and other in _CLAUSE_END:
                clause_end = start
                break
        for position in range(word_end, clause_end):
            if masked[position] == ")" and depth_at[position] == word_depth:
                clause_end = position
                break
        # Split on top-level AND, skipping the AND that belongs to BETWEEN.
        cuts = [word_end]
        pending_between = False
        for start, end, other, other_depth in words[index + 1 :]:
            if start >= clause_end:
                break
            if other_depth != word_depth:
                continue
            if other == "BETWEEN":
                pending_between = True
            elif other == "AND":
                if pending_between:
                    pending_between = False
                else:
                    cuts.extend([start, end])
        cuts.append(clause_end)
        for k in range(0, len(cuts), 2):
            begin, finish = cuts[k], cuts[k + 1]
            text = sql[begin:finish].strip()
            if text:
                offset = sql.index(text, begin)
                predicates.append(Predicate(word, offset, offset + len(text), text))
    return predicates


def drop_predicate(sql: str, predicate: Predicate) -> str:
    return sql[: predicate.start] + "1=1" + sql[predicate.end :]


def predicate_drop_lint(
    sql: str, executor: SqlExecutor, *, max_rows: int = 100
) -> list[DropResult]:
    """Drop each predicate in turn and report whether the result changed."""
    gold: ExecResult = executor.execute(sql, max_rows=max_rows)
    ordered = has_top_level_order_by(sql)
    results: list[DropResult] = []
    for predicate in find_predicates(sql):
        mutated = drop_predicate(sql, predicate)
        try:
            changed = executor.execute(mutated, max_rows=max_rows)
        except ExecError as exc:
            budget = exc.code == ExecErrorCode.BUDGET_EXCEEDED
            results.append(DropResult(predicate, "matters" if budget else "inconclusive"))
            continue
        same = not changed.truncated and (
            compare_results(gold, changed, order_sensitive=ordered) == "match"
        )
        results.append(DropResult(predicate, "redundant" if same else "matters"))
    return results
