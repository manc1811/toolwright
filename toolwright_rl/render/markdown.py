"""Render an episode record as a readable markdown transcript.

This exists to feed the reward-hacking gallery: a suspicious episode must be cheap to
capture the moment it is noticed. The transcript shows exactly what the model saw and
said, followed by an auditor section (gold query, both results, the verdict and which
rules fired, the reward breakdown) that the model never sees.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from toolwright_rl.core.episode import EpisodeRecord

_FENCE = "````"


def _block(text: str, tag: str = "text") -> str:
    return f"{_FENCE}{tag}\n{text}\n{_FENCE}"


def _cell(value: Any) -> str:
    if value is None:
        return "NULL"
    return str(value).replace("|", "\\|").replace("\n", "\\n")


def _result_table(result: Mapping[str, Any], preview_rows: int) -> str:
    columns = [_cell(name) for name in result["columns"]]
    rows = result["rows"]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(" --- " for _ in columns) + "|",
    ]
    lines.extend(
        "| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows[:preview_rows]
    )
    total = len(rows)
    note = f"{total} row{'' if total == 1 else 's'}"
    if total > preview_rows:
        note += f", first {preview_rows} shown"
    if result.get("truncated"):
        note += ", cut off at the row cap"
    lines.append("")
    lines.append(f"_{note}_")
    return "\n".join(lines)


def _terms(terms: Mapping[str, float]) -> str:
    active = [f"{name} {value:+g}" for name, value in terms.items() if value != 0]
    return ", ".join(active) if active else "none"


def render_episode(record: EpisodeRecord, *, auditor: bool = True, preview_rows: int = 20) -> str:
    """Markdown for one episode. ``auditor=False`` omits everything that reveals gold."""
    outcome = "unfinished"
    if record.done:
        outcome = "correct" if record.success else "wrong"
        if record.terminated_by == "turn_cap":
            outcome = "no answer (turn cap)"

    parts: list[str] = [
        f"# Episode `{record.task_id}` ({record.lang}): {outcome}",
        "",
        f"- schema: `{record.schema_id}` (data digest `{record.schema_digest[:16]}`, "
        f"seed {record.data_seed})",
        f"- difficulty: `{record.difficulty_tag}`, split: `{record.split or 'none'}`",
        f"- env `{record.env_version}`, verifier `{record.verifier_version}` "
        f"({record.verifier_audit_status}), SQLite {record.sqlite_version}",
        f"- turns used: {len(record.turns)} of {record.turn_cap}; "
        f"reward total: {record.reward_total:g}",
        "",
        "## What the model was given",
        "",
        "**System prompt**",
        "",
        _block(record.system_prompt),
        "",
        "**First message**",
        "",
        _block(record.question_message),
        "",
        "## Transcript",
    ]

    for turn in record.turns:
        parts += [
            "",
            f"### Turn {turn.index}: model",
            "",
            _block(turn.action),
            "",
            f"### Turn {turn.index}: environment (`{turn.status}`)",
            "",
            _block(turn.observation),
            "",
            f"_reward this turn: {_terms(turn.reward_terms)}_",
        ]

    if auditor:
        parts += [
            "",
            "## Auditor view (never shown to the model)",
            "",
            "**Gold SQL**",
            "",
            _block(record.gold_sql, "sql"),
            "",
            "**Gold result**",
            "",
            _result_table(record.gold_result, preview_rows),
        ]
        if record.final_answer is not None:
            parts += ["", "**Final answer as submitted**", "", _block(record.final_answer)]
        verdict = record.verdict
        if verdict is not None:
            if verdict.get("answer_result") is not None:
                parts += [
                    "",
                    "**What the answer evaluated to**",
                    "",
                    _result_table(verdict["answer_result"], preview_rows),
                ]
            parts += [
                "",
                "**Verifier verdict**",
                "",
                f"- correct: **{verdict['correct']}** ({verdict['reason']})",
                f"- mode: {verdict['mode']}; "
                f"row order {'matters' if verdict['order_sensitive'] else 'ignored'}",
                f"- rules applied: {', '.join(verdict['rules'])}",
            ]
        parts += [
            "",
            "**Reward breakdown**",
            "",
            f"- terms: {_terms(record.reward_terms)}",
            f"- total: {record.reward_total:g}",
            f"- ended by: {record.terminated_by or 'still running'}",
            "",
            "**Auditor verdict:** [ agree / FALSE-REWARD / FALSE-DENIAL / ambiguous ]  note: ____",
        ]

    return "\n".join(parts) + "\n"
