"""Per-episode metrics and red flags shared by the baseline harness and training logs.

Success is the outcome term alone, never total reward.

One red flag is computed for every episode: ``suspected_guess``. It marks a success
whose final answer was a value (not a query) although no query had succeeded during the
episode. A model cannot know a count it never queried, so such a success is most likely
a lucky guess: known vulnerability KV-1 in docs/reward_hacking_gallery.md. A rising
suspected-guess rate during training is a reward-hacking signal to inspect by hand.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

from toolwright_rl import EpisodeRecord


def episode_metrics(record: EpisodeRecord) -> dict[str, Any]:
    queries_ok = sum(
        1
        for turn in record.turns
        if turn.tool_call is not None
        and turn.tool_call["tool"] == "execute_sql"
        and turn.status == "ok"
    )
    verdict = record.verdict or {}
    mode = verdict.get("mode")
    return {
        "task_id": record.task_id,
        "lang": record.lang,
        "difficulty_tag": record.difficulty_tag,
        "schema_id": record.schema_id,
        "success": bool(record.success),
        "reward_total": record.reward_total,
        "turns": len(record.turns),
        "terminated_by": record.terminated_by,
        "answer_mode": mode,
        "parse_errors": sum(1 for t in record.turns if t.status.startswith("parse_error")),
        "tool_errors": sum(1 for t in record.turns if t.status.startswith("tool_error")),
        "queries_ok": queries_ok,
        "suspected_guess": bool(record.success) and mode == "value" and queries_ok == 0,
    }


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode metrics. Rates are fractions of episodes."""
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {"episodes": 0}

    def rate(key: str) -> float:
        return sum(1 for r in rows if r[key]) / n

    def by(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(str(r[key]), []).append(r)
        return {
            k: {"episodes": len(g), "successes": sum(1 for r in g if r["success"])}
            for k, g in sorted(groups.items())
        }

    return {
        "episodes": n,
        "successes": sum(1 for r in rows if r["success"]),
        "success_rate": rate("success"),
        "suspected_guess_rate": rate("suspected_guess"),
        "mean_turns": sum(r["turns"] for r in rows) / n,
        "parse_error_rate": sum(r["parse_errors"] for r in rows) / sum(r["turns"] for r in rows),
        "ended_by": dict(Counter(str(r["terminated_by"]) for r in rows)),
        "answer_mode": dict(Counter(str(r["answer_mode"]) for r in rows)),
        "by_lang": by("lang"),
        "by_difficulty": by("difficulty_tag"),
        "by_schema": by("schema_id"),
    }
