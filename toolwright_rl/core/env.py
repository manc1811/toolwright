"""The Gym-like environment.

    obs = env.reset(task)                           # system prompt + question + table names
    obs, reward, done, info = env.step(action)      # action = the model's raw reply

An episode is a conversation. Each ``step`` takes the model's reply, which must
contain exactly one tool call, and returns what the tool produced. The episode ends on
``final_answer`` or when the turn cap is reached.

Two channels leave this class and they must never mix:

* **Observations** are policy-facing. They contain only the question, table names,
  results of the model's own tool calls, and errors about the model's own output.
* **``info`` and ``episode_record()``** are trainer- and auditor-facing. The record
  contains the gold query and its result. Never render either into a prompt.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolwright_rl._version import __version__
from toolwright_rl.core.episode import (
    RECORD_SCHEMA_VERSION,
    EpisodeRecord,
    Message,
    Observation,
    TerminatedBy,
    TurnRecord,
)
from toolwright_rl.core.reward import (
    OUTCOME,
    SCHEMA_INSPECTION_CREDIT,
    TURN_PENALTY,
    VALID_SQL_BONUS,
    RewardConfig,
    empty_terms,
)
from toolwright_rl.core.tools import (
    EXECUTE_SQL,
    FINAL_ANSWER,
    INSPECT_SCHEMA,
    ToolCall,
    ToolCallParseError,
    parse_tool_call,
    render_tool_docs,
)
from toolwright_rl.envs.sql import verifier
from toolwright_rl.envs.sql.database import ensure_database
from toolwright_rl.envs.sql.executor import (
    ExecError,
    ExecResult,
    ExecutorLimits,
    SqlExecutor,
    format_result,
    result_to_dict,
)
from toolwright_rl.envs.sql.introspect import (
    TableInfo,
    format_table,
    format_table_list,
    read_structure,
)
from toolwright_rl.envs.sql.schemas import SCHEMAS, SchemaSpec
from toolwright_rl.envs.sql.tasks import LANGUAGES, Task, load_tasks

DEFAULT_TURN_CAP = 8
DEFAULT_MAX_ANSWER_ROWS = 100

SYSTEM_PROMPT_TEMPLATE = """\
You answer a question about a SQLite database by calling tools, one call per turn.

Tools:
{tool_docs}

To call a tool, reply with one JSON object inside a fenced code block, like this:

```json
{{"tool": "inspect_schema", "args": {{}}}}
```

Rules:
- Exactly one fenced block per reply. Each ``` marker goes on its own line.
- The JSON object has exactly two keys, "tool" and "args". Every argument is a JSON string.
- You are given table names only. Use inspect_schema to see a table's columns.
- execute_sql shows at most {max_rows} rows per query.
- You have {turn_cap} turns in total. A reply that is not a valid tool call still uses a turn.
- Finish with final_answer. An episode that ends without it earns nothing.\
"""

Policy = Callable[[list[dict[str, str]]], str]


class TaskError(RuntimeError):
    """A task that cannot be run (its gold query fails, is empty, or is too large)."""


@dataclass(frozen=True)
class _Backend:
    spec: SchemaSpec
    executor: SqlExecutor
    tables: tuple[TableInfo, ...]


@dataclass
class _State:
    task: Task
    lang: str
    split: str | None
    backend: _Backend
    gold: ExecResult
    system_prompt: str
    question_message: str
    messages: list[Message]
    turns: list[TurnRecord] = field(default_factory=list)
    totals: dict[str, float] = field(default_factory=empty_terms)
    sql_attempted: bool = False
    inspection_credited: bool = False
    sql_bonus_paid: bool = False
    terminated_by: TerminatedBy | None = None
    final_answer: str | None = None
    verdict: verifier.Verdict | None = None


class ToolwrightEnv:
    """Multi-turn text-to-SQL environment over deterministic SQLite databases."""

    def __init__(
        self,
        *,
        tasks: Sequence[Task] | None = None,
        turn_cap: int = DEFAULT_TURN_CAP,
        reward: RewardConfig | None = None,
        limits: ExecutorLimits | None = None,
        max_answer_rows: int = DEFAULT_MAX_ANSWER_ROWS,
        cache_dir: Path | None = None,
    ) -> None:
        if turn_cap < 1:
            raise ValueError("turn_cap must be >= 1")
        (reward or RewardConfig()).check_success_dominates(turn_cap)
        self._tasks = tuple(tasks) if tasks is not None else load_tasks()
        self._tasks_by_id = {task.task_id: task for task in self._tasks}
        self._turn_cap = turn_cap
        self._reward = reward or RewardConfig()
        self._limits = limits or ExecutorLimits()
        self._max_answer_rows = max_answer_rows
        self._cache_dir = cache_dir
        self._backends: dict[str, _Backend] = {}
        self._state: _State | None = None

    @property
    def tasks(self) -> tuple[Task, ...]:
        return self._tasks

    @property
    def turn_cap(self) -> int:
        return self._turn_cap

    @property
    def reward_config(self) -> RewardConfig:
        return self._reward

    def close(self) -> None:
        for backend in self._backends.values():
            backend.executor.close()
        self._backends.clear()
        self._state = None

    def __enter__(self) -> ToolwrightEnv:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _backend(self, schema_id: str) -> _Backend:
        backend = self._backends.get(schema_id)
        if backend is None:
            spec = SCHEMAS[schema_id]
            path = ensure_database(spec, self._cache_dir)
            backend = _Backend(spec, SqlExecutor(path, self._limits), read_structure(path))
            self._backends[schema_id] = backend
        return backend

    def reset(self, task: Task | str, *, lang: str = "en", split: str | None = None) -> Observation:
        """Start an episode. ``split`` is only recorded, for the audit log."""
        if isinstance(task, str):
            task = self._tasks_by_id[task]
        if lang not in LANGUAGES:
            raise ValueError(f"unknown language {lang!r}; expected one of {LANGUAGES}")

        backend = self._backend(task.schema_id)
        try:
            gold = backend.executor.execute(task.gold_sql, max_rows=self._max_answer_rows)
        except ExecError as exc:
            raise TaskError(f"task {task.task_id}: gold query failed ({exc.code})") from None
        if gold.truncated:
            raise TaskError(
                f"task {task.task_id}: gold result exceeds {self._max_answer_rows} rows"
            )
        if not gold.rows:
            raise TaskError(f"task {task.task_id}: gold result is empty")

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            tool_docs=render_tool_docs(),
            max_rows=self._limits.max_rows,
            turn_cap=self._turn_cap,
        )
        question_message = f"Question: {task.question(lang)}\n\n{format_table_list(backend.tables)}"
        self._state = _State(
            task=task,
            lang=lang,
            split=split,
            backend=backend,
            gold=gold,
            system_prompt=system_prompt,
            question_message=question_message,
            messages=[Message("system", system_prompt), Message("user", question_message)],
        )
        return Observation(tuple(self._state.messages), question_message, self._turn_cap)

    def step(self, action: str) -> tuple[Observation, float, bool, dict[str, Any]]:
        state = self._state
        if state is None:
            raise RuntimeError("call reset() before step()")
        if state.terminated_by is not None:
            raise RuntimeError("the episode is over; call reset()")

        index = len(state.turns) + 1
        terms = empty_terms()
        detail: dict[str, Any] = {}
        call: ToolCall | None = None

        try:
            call = parse_tool_call(action)
        except ToolCallParseError as exc:
            status = f"parse_error:{exc.code}"
            text = f"Error: {exc.message}"
        else:
            status, text = self._dispatch(state, call, terms, detail)

        if state.terminated_by is None and index >= self._turn_cap:
            state.terminated_by = "turn_cap"
            text += "\n\nTurn limit reached. The episode is over."
        if state.verdict is not None and state.verdict.correct and self._reward.turn_penalty:
            # The turn penalty is charged only on success, for every turn used, at the
            # end. Charging failures too made a fast wrong answer score higher than a
            # slow honest attempt (reward_hacking_gallery.md, case 4).
            terms[TURN_PENALTY] = -self._reward.turn_penalty * index
        turns_remaining = 0 if state.terminated_by else self._turn_cap - index
        if state.terminated_by is None:
            text += f"\n\n[turns left: {turns_remaining}]"

        state.messages.append(Message("assistant", action))
        state.messages.append(Message("user", text))
        state.turns.append(
            TurnRecord(
                index=index,
                action=action,
                tool_call=None if call is None else call.to_dict(),
                status=status,
                observation=text,
                reward_terms=dict(terms),
                detail=detail,
            )
        )
        for name, value in terms.items():
            state.totals[name] += value

        done = state.terminated_by is not None
        info: dict[str, Any] = {
            "turn": index,
            "tool": None if call is None else call.tool,
            "status": status,
            "reward_terms": dict(terms),
        }
        if done:
            info["terminated_by"] = state.terminated_by
            info["success"] = bool(state.verdict and state.verdict.correct)
            info["episode_reward_terms"] = dict(state.totals)
            info["episode_reward"] = sum(state.totals.values())
        observation = Observation(tuple(state.messages), text, turns_remaining)
        return observation, sum(terms.values()), done, info

    def _dispatch(
        self, state: _State, call: ToolCall, terms: dict[str, float], detail: dict[str, Any]
    ) -> tuple[str, str]:
        backend = state.backend

        if call.tool == INSPECT_SCHEMA.name:
            table_name = call.args.get("table")
            if table_name is None:
                text = format_table_list(backend.tables)
            else:
                matches = [t for t in backend.tables if t.name.lower() == table_name.lower()]
                if not matches:
                    listing = format_table_list(backend.tables)
                    return (
                        "tool_error:no_such_table",
                        f"Error: there is no table named {table_name!r}. {listing}",
                    )
                text = format_table(matches[0])
            if not state.sql_attempted and not state.inspection_credited:
                state.inspection_credited = True
                terms[SCHEMA_INSPECTION_CREDIT] = self._reward.schema_inspection_credit
            return "ok", text

        if call.tool == EXECUTE_SQL.name:
            state.sql_attempted = True
            try:
                result = backend.executor.execute(call.args["query"])
            except ExecError as exc:
                return f"tool_error:{exc.code}", f"Error: {exc.message}"
            if not state.sql_bonus_paid:
                # Paid once per episode. Paying per query let a policy farm reward by
                # repeating any valid query (reward_hacking_gallery.md, case 2).
                state.sql_bonus_paid = True
                terms[VALID_SQL_BONUS] = self._reward.valid_sql_bonus
            detail.update(
                row_count=len(result.rows), truncated=result.truncated, vm_steps=result.vm_steps
            )
            return "ok", format_result(result)

        if call.tool != FINAL_ANSWER.name:
            raise AssertionError(f"unhandled tool {call.tool!r}")
        answer = call.args["answer"]
        verdict = verifier.verify(
            answer,
            gold_sql=state.task.gold_sql,
            gold_result=state.gold,
            executor=backend.executor,
            max_answer_rows=self._max_answer_rows,
        )
        state.final_answer = answer
        state.verdict = verdict
        state.terminated_by = "final_answer"
        terms[OUTCOME] = 1.0 if verdict.correct else 0.0
        return "ok", "Answer submitted. The episode is over."

    def episode_record(self) -> EpisodeRecord:
        """The audit record of the current episode. Contains gold data: auditor-only."""
        state = self._state
        if state is None:
            raise RuntimeError("no episode: call reset() first")
        return EpisodeRecord(
            record_schema_version=RECORD_SCHEMA_VERSION,
            env_version=__version__,
            verifier_version=verifier.VERIFIER_VERSION,
            verifier_audit_status=verifier.AUDIT_STATUS,
            sqlite_version=sqlite3.sqlite_version,
            task_id=state.task.task_id,
            schema_id=state.task.schema_id,
            schema_digest=state.backend.spec.digest,
            data_seed=state.backend.spec.seed,
            lang=state.lang,
            difficulty_tag=state.task.difficulty_tag,
            split=state.split,
            turn_cap=self._turn_cap,
            reward_config=self._reward.to_dict(),
            system_prompt=state.system_prompt,
            question_message=state.question_message,
            turns=tuple(state.turns),
            terminated_by=state.terminated_by,
            final_answer=state.final_answer,
            gold_sql=state.task.gold_sql,
            gold_result=result_to_dict(state.gold),
            verdict=None if state.verdict is None else state.verdict.to_dict(),
            reward_terms=dict(state.totals),
            reward_total=sum(state.totals.values()),
        )


def run_episode(
    env: ToolwrightEnv,
    task: Task | str,
    policy: Policy,
    *,
    lang: str = "en",
    split: str | None = None,
) -> EpisodeRecord:
    """Play one episode with ``policy``: chat messages in, the model's reply out."""
    observation = env.reset(task, lang=lang, split=split)
    done = False
    while not done:
        observation, _, done, _ = env.step(policy(observation.as_chat()))
    return env.episode_record()
