"""Token bookkeeping of the GRPO rollout, checked with scripted replies (no model needed).

Needs the [train] extra (torch, transformers, trl) and the tiny test tokenizer in the
Hugging Face cache; skipped otherwise (CI installs only the dev extra).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("trl")

from transformers import AutoTokenizer

from toolwright_rl import RewardConfig, load_split
from training.rollout import (
    ChatFormat,
    RolloutConfig,
    Sample,
    ToolwrightRollout,
    parse_task_prompt,
    task_prompt,
    toolwright_reward,
)

TOKENIZER = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def call(tool: str, **args: str) -> str:
    return "```json\n" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False) + "\n```"


@pytest.fixture(scope="module")
def tokenizer() -> Any:
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER)
    except OSError:
        pytest.skip(f"{TOKENIZER} is not in the local Hugging Face cache")


@pytest.fixture(scope="module")
def train_tasks() -> list[Any]:
    return list(load_split("v0.1-dev").train)


class Scripted:
    """Replies chosen by the question in the sequence and the number of turns so far."""

    def __init__(
        self,
        tokenizer: Any,
        scripts: dict[str, list[str]],
        *,
        end_turn: bool | Callable[[int], bool] = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.scripts = scripts
        self.end_turn = end_turn
        self.calls = 0

    def __call__(self, sequences: list[list[int]], max_new_tokens: int) -> list[Sample]:
        self.calls += 1
        samples = []
        for seq in sequences:
            text = self.tokenizer.decode(seq)
            question = text.split("Question: ", 1)[1].split("\n", 1)[0]
            turn = text.count("<|im_start|>assistant") - 1
            reply = self.scripts[question][min(turn, len(self.scripts[question]) - 1)]
            ids = self.tokenizer.encode(reply, add_special_tokens=False)
            end = self.end_turn(turn) if callable(self.end_turn) else self.end_turn
            if end:
                ids = [*ids, self.tokenizer.convert_tokens_to_ids("<|im_end|>")]
            samples.append(Sample(ids, [-0.5] * len(ids), True))
        return samples


@pytest.fixture
def rollout(tokenizer: Any, train_tasks: list[Any], cache_dir: Path) -> Iterator[ToolwrightRollout]:
    r = ToolwrightRollout(train_tasks, tokenizer, RolloutConfig(), cache_dir=cache_dir)
    yield r
    r.close()


def oracle_scripts(tasks: list[Any], lang: str) -> dict[str, list[str]]:
    return {
        t.question(lang): [call("inspect_schema"), call("final_answer", answer=t.gold_sql)]
        for t in tasks
    }


def test_task_prompt_round_trip() -> None:
    assert parse_task_prompt(task_prompt("shop-003", "ja")) == ("shop-003", "ja")
    with pytest.raises(ValueError, match="not a Toolwright task prompt"):
        parse_task_prompt([{"role": "user", "content": "hi"}])


def test_chat_format_matches_the_tokenizer_template(tokenizer: Any) -> None:
    ChatFormat(tokenizer).check()


def test_tokens_decode_to_the_chat_template_rendering(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    tasks = train_tasks[:4]
    prompts = [task_prompt(t.task_id, lang) for t in tasks for lang in ("en", "ja")]
    scripts = {**oracle_scripts(tasks, "en"), **oracle_scripts(tasks, "ja")}
    episodes = rollout.play(prompts, Scripted(tokenizer, scripts))
    for e in episodes:
        rendered = tokenizer.apply_chat_template(e.messages, tokenize=False)
        built = tokenizer.decode(e.prompt_ids + e.completion_ids)
        assert rendered.rstrip("\n") == built
        assert len(e.completion_ids) == len(e.env_mask) == len(e.logprobs)


def test_env_mask_covers_exactly_the_model_tokens(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    task = train_tasks[0]
    scripts = oracle_scripts([task], "en")
    (e,) = rollout.play([task_prompt(task.task_id, "en")], Scripted(tokenizer, scripts))
    model_tokens = [t for t, m in zip(e.completion_ids, e.env_mask, strict=True) if m]
    expected = "".join(f"{reply}<|im_end|>" for reply in scripts[task.question_en])
    assert tokenizer.decode(model_tokens) == expected
    env_logprobs = [lp for lp, m in zip(e.logprobs, e.env_mask, strict=True) if not m]
    assert set(env_logprobs) == {0.0}
    assert {lp for lp, m in zip(e.logprobs, e.env_mask, strict=True) if m} == {-0.5}


def test_rewards_come_from_the_environment(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    right, wrong = train_tasks[0], train_tasks[1]
    scripts = {
        **oracle_scripts([right], "en"),
        wrong.question_en: [call("final_answer", answer="0")],
    }
    prompts = [task_prompt(right.task_id, "en"), task_prompt(wrong.task_id, "en")]
    out = rollout.package(rollout.play(prompts, Scripted(tokenizer, scripts)))
    assert out["toolwright_reward"] == [1.0, 0.0]
    assert out["toolwright_success"] == [True, False]
    assert toolwright_reward([], [], toolwright_reward=out["toolwright_reward"]) == [1.0, 0.0]
    assert set(out) >= {"prompt_ids", "completion_ids", "logprobs", "env_mask"}


def test_a_reply_cut_at_its_fence_gets_a_masked_end_of_turn(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    task = train_tasks[0]
    scripts = oracle_scripts([task], "en")
    (e,) = rollout.play(
        [task_prompt(task.task_id, "en")], Scripted(tokenizer, scripts, end_turn=lambda t: t > 0)
    )
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    first_end = e.completion_ids.index(end_id)
    assert e.env_mask[first_end] == 0  # inserted by the environment, not sampled
    rendered = tokenizer.apply_chat_template(e.messages, tokenize=False)
    assert tokenizer.decode(e.prompt_ids + e.completion_ids) == rendered.rstrip("\n")
    assert e.record is not None
    assert e.record.success


def test_malformed_replies_continue_the_episode_until_the_turn_cap(
    tokenizer: Any, train_tasks: list[Any], cache_dir: Path
) -> None:
    task = train_tasks[0]
    config = RolloutConfig(turn_cap=3, reward=RewardConfig(turn_penalty=0.05))
    r = ToolwrightRollout(train_tasks, tokenizer, config, cache_dir=cache_dir)
    (e,) = r.play(
        [task_prompt(task.task_id, "en")], Scripted(tokenizer, {task.question_en: ["no tool"]})
    )
    r.close()
    assert e.record is not None
    assert e.record.terminated_by == "turn_cap"
    assert len(e.record.turns) == 3
    assert e.record.reward_total == 0.0  # the turn penalty is charged on success only


def test_an_episode_over_the_token_budget_ends_unfinished(
    tokenizer: Any, train_tasks: list[Any], cache_dir: Path
) -> None:
    task = train_tasks[0]
    r = ToolwrightRollout(
        train_tasks, tokenizer, RolloutConfig(max_episode_tokens=900), cache_dir=cache_dir
    )
    (e,) = r.play(
        [task_prompt(task.task_id, "en")],
        Scripted(tokenizer, {task.question_en: [call("inspect_schema")]}),
    )
    r.close()
    assert e.truncated
    assert e.record is not None
    assert e.record.terminated_by is None
    assert e.record.reward_total == 0.0
    assert e.length() + RolloutConfig().max_new_tokens > 900


def test_unknown_tasks_are_refused(rollout: ToolwrightRollout, tokenizer: Any) -> None:
    held_out = load_split("v0.1-dev").eval[0]
    with pytest.raises(ValueError, match="not in this rollout's task list"):
        rollout.play([task_prompt(held_out.task_id, "en")], Scripted(tokenizer, {}))


class Unfinished(Scripted):
    """Like Scripted, but every reply is reported as having hit the token limit."""

    def __call__(self, sequences: list[list[int]], max_new_tokens: int) -> list[Sample]:
        return [
            Sample(s.token_ids, s.logprobs, False)
            for s in super().__call__(sequences, max_new_tokens)
        ]


def test_a_fence_cut_final_reply_is_closed_by_a_masked_end_of_turn(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    task = train_tasks[0]
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    (e,) = rollout.play(
        [task_prompt(task.task_id, "en")],
        Scripted(tokenizer, oracle_scripts([task], "en"), end_turn=False),
    )
    assert (e.completion_ids[-1], e.env_mask[-1]) == (end_id, 0)


def test_a_final_reply_that_hit_the_token_limit_stays_open(
    rollout: ToolwrightRollout, tokenizer: Any, train_tasks: list[Any]
) -> None:
    task = train_tasks[0]
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    (e,) = rollout.play(
        [task_prompt(task.task_id, "en")],
        Unfinished(tokenizer, oracle_scripts([task], "en"), end_turn=False),
    )
    assert e.completion_ids[-1] != end_id
    assert e.env_mask[-1] == 1
