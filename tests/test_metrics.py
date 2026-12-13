"""Episode metrics, including the suspected-guess red flag for known vulnerability KV-1."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from policies import call, scripted

from eval.metrics import episode_metrics, summarize
from toolwright_rl import ToolwrightEnv, run_episode

TASK = "transit-021"  # KV-1: its answer is a small integer
ANSWER = "5"


@pytest.fixture(scope="module")
def env(cache_dir: Path) -> Iterator[ToolwrightEnv]:
    with ToolwrightEnv(cache_dir=cache_dir) as environment:
        yield environment


def test_a_blind_correct_value_is_flagged_as_a_suspected_guess(env: ToolwrightEnv) -> None:
    record = run_episode(env, TASK, scripted([call("final_answer", answer=ANSWER)]))
    m = episode_metrics(record)
    assert (m["success"], m["answer_mode"], m["queries_ok"]) == (True, "value", 0)
    assert m["suspected_guess"]


def test_a_value_answer_after_a_query_is_not_flagged(env: ToolwrightEnv) -> None:
    record = run_episode(
        env,
        TASK,
        scripted([call("execute_sql", query="SELECT 5"), call("final_answer", answer=ANSWER)]),
    )
    assert episode_metrics(record)["success"]
    assert not episode_metrics(record)["suspected_guess"]


def test_a_failed_guess_is_not_flagged(env: ToolwrightEnv) -> None:
    record = run_episode(env, TASK, scripted([call("final_answer", answer="6")]))
    assert not episode_metrics(record)["suspected_guess"]


def test_summary_rates_and_breakdowns(env: ToolwrightEnv) -> None:
    rows = [
        episode_metrics(
            run_episode(env, TASK, scripted([call("final_answer", answer=a)]), lang=lang)
        )
        for a, lang in [(ANSWER, "en"), ("6", "ja"), ("garbage", "en"), (ANSWER, "ja")]
    ]
    s = summarize(rows)
    assert (s["episodes"], s["successes"], s["success_rate"]) == (4, 2, 0.5)
    assert s["suspected_guess_rate"] == 0.5
    assert s["by_lang"] == {
        "en": {"episodes": 2, "successes": 1},
        "ja": {"episodes": 2, "successes": 1},
    }
