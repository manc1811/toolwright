"""The prompted baseline's prompt: the environment's own system prompt plus worked examples.

The plan requires a strong baseline (tool docs, two or three few-shot episodes,
self-correction on execution errors, same turn cap). The tool docs and rules are already
in the environment's system prompt. This module adds two worked example episodes and
three short reminders, appended to the system message on the policy side. The
environment, and so the reward, is untouched.

The examples are real episodes: they are played against the environment by a script,
so every observation in them is exactly what the environment returns. They come from
TRAIN tasks only, and ``build_examples`` refuses an example task that is on the eval
side of the split (few-shot contamination).

Self-correction needs no extra machinery. The environment returns each SQL error as an
observation and the model has the remaining turns to fix it. The first example shows
that happening.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from toolwright_rl import Split, Task, ToolwrightEnv

FEW_SHOT_TASKS: tuple[str, ...] = ("shop-015", "transit-018")
"""Fixed, from the train side of v0.1-dev. Changing them changes the baseline: new run."""

REMINDERS = """\
Before you answer:
- Look at the table definitions you need before writing a query.
- When the question names a value (a status, a name, a category), check how it is
  stored with a small query first.
- If a query fails, read the error, fix the query and try again.
- Check that your query applies every condition in the question, and nothing else."""


def _call(tool: str, **args: str) -> str:
    payload = json.dumps({"tool": tool, "args": args}, ensure_ascii=False)
    return f"```json\n{payload}\n```"


Step = Callable[[ToolwrightEnv], str]


def _scripts() -> dict[str, list[str | Callable[[ToolwrightEnv], str]]]:
    def value_answer(env: ToolwrightEnv) -> str:
        cell = env.episode_record().gold_result["rows"][0][0]
        return _call("final_answer", answer=str(cell))

    return {
        # Inspect two tables, probe how statuses are stored, make a mistake (there is no
        # c.id column), recover from the error, then answer with the value.
        "shop-015": [
            _call("inspect_schema", table="orders"),
            _call("inspect_schema", table="customers"),
            _call("execute_sql", query="SELECT DISTINCT status FROM orders"),
            _call(
                "execute_sql",
                query=(
                    "SELECT COUNT(*) FROM orders o JOIN customers c ON c.id = o.customer_id "
                    "WHERE o.status = 'delivered' AND o.ship_pref_code <> c.pref_code"
                ),
            ),
            _call(
                "execute_sql",
                query=(
                    "SELECT COUNT(*) FROM orders o JOIN customers c "
                    "ON c.customer_id = o.customer_id "
                    "WHERE o.status = 'delivered' AND o.ship_pref_code <> c.pref_code"
                ),
            ),
            value_answer,
        ],
        # Inspect two tables, then answer with a query instead of a value.
        "transit-018": [
            _call("inspect_schema", table="delays"),
            _call("inspect_schema", table="lines"),
            _call(
                "final_answer",
                answer=(
                    "SELECT COUNT(*) FROM delays d JOIN lines l ON l.line_id = d.line_id "
                    "WHERE d.cause = '大雨' AND l.opened_year < 1950"
                ),
            ),
        ],
    }


def _render(env: ToolwrightEnv, task: Task, lang: str, steps: list[str | Step]) -> str:
    obs = env.reset(task, lang=lang)
    lines = [f"User: {obs.text}"]
    for step in steps:
        action = step if isinstance(step, str) else step(env)
        obs, _, done, _ = env.step(action)
        lines.append(f"Assistant:\n{action}")
        lines.append(f"User: {obs.text}")
        if done:
            break
    record = env.episode_record()
    if not record.success:
        raise RuntimeError(f"few-shot example {task.task_id} ({lang}) is not a correct episode")
    return "\n\n".join(lines)


def build_examples(env: ToolwrightEnv, split: Split, lang: str) -> str:
    """The worked-examples block for one language, played live against ``env``."""
    eval_ids = {t.task_id for t in split.eval}
    train = {t.task_id: t for t in split.train}
    scripts = _scripts()
    blocks = []
    for number, task_id in enumerate(FEW_SHOT_TASKS, start=1):
        if task_id in eval_ids or task_id not in train:
            raise ValueError(f"few-shot task {task_id} must be on the train side of the split")
        body = _render(env, train[task_id], lang, scripts[task_id])
        blocks.append(f"### Example {number}\n\n{body}")
    header = (
        "## Worked examples\n\n"
        "These are complete episodes on other questions. Each reply contains exactly one "
        "tool call."
    )
    return "\n\n".join([header, *blocks, REMINDERS])


def with_examples(messages: list[dict[str, str]], examples: str) -> list[dict[str, str]]:
    """A copy of ``messages`` with the examples appended to the system message."""
    if not messages or messages[0]["role"] != "system":
        raise ValueError("expected the conversation to start with the system message")
    first = {"role": "system", "content": f"{messages[0]['content']}\n\n{examples}"}
    return [first, *messages[1:]]
