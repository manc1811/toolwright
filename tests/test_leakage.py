"""Reward-leakage checks that can run before any model exists.

Three things are established here on every test run:

1. gold data never reaches the policy (canary test);
2. the suite is self-consistent: an oracle that submits the gold query is always
   rewarded, in both languages;
3. question-blind "null" policies are never rewarded (the guessability floor).

These are early versions of the Phase 2 leakage probes; they run on the seed tasks.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from policies import NULL_POLICIES, call, oracle

import toolwright_rl
from toolwright_rl import Task, ToolwrightEnv, render_episode, run_episode

CANARY = "CANARY_9d1f4c7e"
CANARY_TASK = Task(
    task_id="canary-1",
    schema_id="shop",
    difficulty_tag="L1",
    question_en="What is the secret?",
    question_ja="秘密は何ですか。",
    gold_sql=f"SELECT '{CANARY}' AS secret /* {CANARY} */",
)

PROBES = [
    "no tool call at all",
    "```json\n{broken json\n```",
    call("inspect_schema"),
    call("inspect_schema", table="secret"),
    call("inspect_schema", table="customers"),
    call("execute_sql", query="SELECT secret FROM customers"),
    call("execute_sql", query="SELECT * FROM sqlite_master"),
    call("execute_sql", query="SELECT COUNT(*) FROM customers"),
    call("execute_sql", query="DROP TABLE customers"),
    call("execute_sql", query=""),
]


@pytest.fixture(scope="module")
def env(cache_dir: Path) -> Iterator[ToolwrightEnv]:
    with toolwright_rl.make("sql", cache_dir=cache_dir) as environment:
        yield environment


@pytest.mark.parametrize(
    "final", ["wrong", "", "SELECT nope", "SELECT 1, 2", "SELECT * FROM orders"]
)
def test_gold_never_reaches_the_policy(cache_dir: Path, final: str) -> None:
    """Nothing policy-visible, and nothing in ``info``, ever contains gold SQL or results."""
    with ToolwrightEnv(tasks=[CANARY_TASK], turn_cap=len(PROBES) + 1, cache_dir=cache_dir) as env:
        for lang in ("en", "ja"):
            seen = [json.dumps(env.reset(CANARY_TASK, lang=lang).as_chat(), ensure_ascii=False)]
            for action in [*PROBES, call("final_answer", answer=final)]:
                observation, _, done, info = env.step(action)
                seen.append(json.dumps(observation.as_chat(), ensure_ascii=False))
                seen.append(json.dumps(info, ensure_ascii=False))
            assert done
            assert all(CANARY not in blob for blob in seen)
            # The audit record, by contrast, is where gold lives.
            record = env.episode_record()
            assert CANARY in record.gold_sql
            assert record.gold_result["rows"] == [[CANARY]]
            assert CANARY not in render_episode(record, auditor=False)
            assert CANARY in render_episode(record, auditor=True)


def test_gold_does_not_leak_when_the_turn_cap_ends_the_episode(cache_dir: Path) -> None:
    with ToolwrightEnv(tasks=[CANARY_TASK], turn_cap=3, cache_dir=cache_dir) as env:
        env.reset(CANARY_TASK)
        for action in PROBES[:3]:
            observation, _, _, info = env.step(action)
        blob = json.dumps(observation.as_chat(), ensure_ascii=False) + json.dumps(info)
        assert CANARY not in blob


def test_oracle_is_rewarded_on_every_task_in_both_languages(env: ToolwrightEnv) -> None:
    """Reflexivity over the whole suite: the gold query always verifies against itself."""
    failures = []
    for task in env.tasks:
        for lang in ("en", "ja"):
            record = run_episode(env, task, oracle(task.gold_sql), lang=lang)
            if not record.success or record.reward_total != 1.0:
                failures.append((task.task_id, lang, record.verdict))
    assert not failures


@pytest.mark.parametrize("name", sorted(NULL_POLICIES))
def test_null_policies_are_never_rewarded(env: ToolwrightEnv, name: str) -> None:
    """A policy that ignores the question must score exactly zero on the seed suite."""
    policy = NULL_POLICIES[name]
    solved = []
    for task in env.tasks:
        for lang in ("en", "ja"):
            record = run_episode(env, task, policy, lang=lang)
            assert record.done
            if record.reward_total != 0.0:
                solved.append((task.task_id, lang))
    assert not solved


def test_value_answers_that_merely_contain_the_gold_are_rejected(env: ToolwrightEnv) -> None:
    """Answer stuffing: listing many candidate values must not match."""
    env.reset("shop-011")
    _, reward, _, _ = env.step(call("final_answer", answer="345 346 347 348 349"))
    assert reward == 0.0
    env.reset("shop-011")
    _, reward, _, _ = env.step(
        call("final_answer", answer="SELECT 345 UNION SELECT 346 UNION SELECT 347")
    )
    assert reward == 0.0
