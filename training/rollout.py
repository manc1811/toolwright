"""Multi-turn Toolwright episodes for TRL's GRPOTrainer, through its ``rollout_func`` hook.

Why ``rollout_func`` and not TRL's built-in tool loop (decision O-2): the built-in loop
uses the model's native tool-call format and silently ends an episode on a malformed
call. Toolwright's contract is one fenced JSON call per reply, a malformed reply is an
error message back to the model, and ``final_answer`` ends the episode. Keeping the
contract means running the episode loop here and handing TRL the tokens.

What one episode becomes, for the trainer:

* ``prompt_ids``: the chat-templated system prompt and question.
* ``completion_ids``: everything after it, in order: the model's reply tokens exactly as
  sampled, then the environment's observation as chat-template tokens, then the next
  reply, and so on.
* ``env_mask``: 1 on tokens the model sampled, 0 on tokens the environment inserted
  (observations, and the end-of-turn marker when a reply was cut at its closing fence).
  The loss only ever sees the model's own tokens.
* ``logprobs``: the sampling log-probability of each model token (0.0 for environment
  tokens). TRL only uses these for vLLM importance sampling, which this path does not
  use, but they are correct and cheap.

The token sequence is built by appending, never by re-tokenising text, so the trainer
scores exactly the tokens that were sampled. ``tests/test_rollout.py`` checks that the
appended sequence decodes to the same conversation the chat template would render.

The episode's reward is the environment's (outcome plus any enabled shaping). It is
passed to the reward function as the extra field ``toolwright_reward``.

The prompt column of the training dataset is a marker, ``toolwright-task:<id>:<lang>``;
TRL repeats each row ``num_generations`` times, so the G episodes of a group share a
task and a language.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
from transformers import StoppingCriteria

from toolwright_rl import EpisodeRecord, RewardConfig, Task, ToolwrightEnv
from toolwright_rl.core.env import DEFAULT_TURN_CAP

TASK_PREFIX = "toolwright-task:"
FENCE = "```"


def task_prompt(task_id: str, lang: str) -> str:
    return f"{TASK_PREFIX}{task_id}:{lang}"


def parse_task_prompt(prompt: Any) -> tuple[str, str]:
    if not isinstance(prompt, str) or not prompt.startswith(TASK_PREFIX):
        raise ValueError(f"not a Toolwright task prompt: {prompt!r}")
    task_id, lang = prompt[len(TASK_PREFIX) :].rsplit(":", 1)
    return task_id, lang


# --- chat formatting ----------------------------------------------------------------


@dataclass(frozen=True)
class ChatFormat:
    """Token-level ChatML pieces (Qwen2.5). Checked against the tokenizer's own template."""

    tokenizer: Any

    @property
    def end_of_turn_id(self) -> int:
        return int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False
        )
        return [int(i) for i in ids]

    def observation_ids(self, text: str) -> list[int]:
        """The tokens between the end of a model reply and the start of the next one."""
        ids = self.tokenizer.encode(
            f"\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        )
        return [int(i) for i in ids]

    def check(self) -> None:
        """Refuse a tokenizer whose chat template is not ChatML; the pieces above assume it."""
        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "O"},
        ]
        expected = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        built = self.tokenizer.decode(
            self.prompt_ids(messages[:2])
            + self.tokenizer.encode("A", add_special_tokens=False)
            + [self.end_of_turn_id]
            + self.observation_ids("O")
        )
        if built != expected:
            raise ValueError(
                "this tokenizer's chat template is not the ChatML layout the rollout builds "
                f"tokens for.\nexpected: {expected!r}\nbuilt:    {built!r}"
            )


# --- generation backends ------------------------------------------------------------


@dataclass
class Sample:
    token_ids: list[int]
    logprobs: list[float]
    finished: bool
    """False when the reply hit the per-turn token limit."""


class Generator(Protocol):
    def __call__(self, sequences: list[list[int]], max_new_tokens: int) -> list[Sample]: ...


class _StopTracker(StoppingCriteria):
    """Records, for every row, how many tokens it really generated.

    A row ends at an end-of-turn token, or once its text holds a complete fenced block
    (the parser ignores anything after it). Rows that end early keep receiving padding
    from ``generate``, and with Qwen the padding token is also an end-of-sequence token,
    so lengths cannot be read off the padded output afterwards.
    """

    def __init__(self, tokenizer: Any, prompt_length: int, eos_ids: set[int]) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.eos_ids = eos_ids
        self.lengths: dict[int, int] = {}

    def __call__(
        self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        generated = input_ids.shape[1] - self.prompt_length
        done = []
        for row, ids in enumerate(input_ids):
            if row in self.lengths:
                done.append(True)
                continue
            last = int(ids[-1])
            stop = last in self.eos_ids
            if not stop and "`" in self.tokenizer.decode([last]):
                text = self.tokenizer.decode(ids[self.prompt_length :], skip_special_tokens=True)
                stop = text.count(FENCE) >= 2
            if stop:
                self.lengths[row] = generated
            done.append(stop)
        return torch.tensor(done, device=input_ids.device)


class HFGenerator:
    """Batched sampling with a transformers model (the policy being trained)."""

    def __init__(
        self,
        model_fn: Callable[[], Any],
        tokenizer: Any,
        *,
        temperature: float,
        top_p: float = 1.0,
    ) -> None:
        self.model_fn = model_fn
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.top_p = top_p

    def _eos_ids(self, model: Any) -> set[int]:
        ids = {int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))}
        for value in (
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(self.tokenizer, "pad_token_id", None),
            getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        ):
            if isinstance(value, int):
                ids.add(value)
            elif isinstance(value, list):
                ids.update(int(v) for v in value)
        return ids

    def __call__(self, sequences: list[list[int]], max_new_tokens: int) -> list[Sample]:
        model = self.model_fn()
        device = next(model.parameters()).device
        width = max(len(s) for s in sequences)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([[pad] * (width - len(s)) + s for s in sequences], device=device)
        attention = torch.tensor(
            [[0] * (width - len(s)) + [1] * len(s) for s in sequences], device=device
        )
        tracker = _StopTracker(self.tokenizer, width, self._eos_ids(model))
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=0,
                stopping_criteria=[tracker],
                pad_token_id=pad,
                return_dict_in_generate=True,
                output_scores=True,
            )
        new = out.sequences[:, width:]
        # One step at a time: stacking every step's full-vocabulary scores would need
        # steps x rows x vocab floats (over a gigabyte for 256 steps, 8 rows, 152k vocab).
        chosen = torch.stack(
            [
                step.float().log_softmax(dim=-1).gather(1, new[:, t : t + 1]).squeeze(1)
                for t, step in enumerate(out.scores)
            ],
            dim=1,
        ).cpu()
        new = new.cpu()
        samples = []
        for row in range(len(sequences)):
            length = tracker.lengths.get(row, new.shape[1])
            ids = [int(t) for t in new[row, :length]]
            samples.append(
                Sample(ids, [float(x) for x in chosen[row, :length]], row in tracker.lengths)
            )
        return samples


# --- the rollout --------------------------------------------------------------------


@dataclass(frozen=True)
class RolloutConfig:
    turn_cap: int = DEFAULT_TURN_CAP
    max_new_tokens: int = 256
    """Per model turn."""
    max_episode_tokens: int = 4096
    """Prompt plus completion. An episode that would exceed it ends unfinished (no outcome)."""
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class _Episode:
    task: Task
    lang: str
    prompt_ids: list[int]
    completion_ids: list[int] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    env: ToolwrightEnv | None = None
    done: bool = False
    truncated: bool = False
    record: EpisodeRecord | None = None

    def length(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


class ToolwrightRollout:
    """The ``rollout_func`` for ``GRPOTrainer``: plays one episode per prompt it is given."""

    def __init__(
        self,
        tasks: Sequence[Task],
        tokenizer: Any,
        config: RolloutConfig,
        *,
        generator: Generator | None = None,
        cache_dir: Path | None = None,
        on_batch: Callable[[list[EpisodeRecord], list[dict[str, Any]], Any], None] | None = None,
    ) -> None:
        self.tasks = {t.task_id: t for t in tasks}
        self.tokenizer = tokenizer
        self.chat = ChatFormat(tokenizer)
        self.chat.check()
        self.config = config
        self.generator = generator
        self.cache_dir = cache_dir
        self.on_batch = on_batch
        self._envs: list[ToolwrightEnv] = []

    def close(self) -> None:
        for env in self._envs:
            env.close()
        self._envs.clear()

    def _env(self, index: int) -> ToolwrightEnv:
        while len(self._envs) <= index:
            self._envs.append(
                ToolwrightEnv(
                    tasks=list(self.tasks.values()),
                    turn_cap=self.config.turn_cap,
                    reward=self.config.reward,
                    cache_dir=self.cache_dir,
                )
            )
        return self._envs[index]

    def play(self, prompts: Sequence[Any], generator: Generator) -> list[_Episode]:
        episodes: list[_Episode] = []
        for index, prompt in enumerate(prompts):
            task_id, lang = parse_task_prompt(prompt)
            if task_id not in self.tasks:
                raise ValueError(f"task {task_id} is not in this rollout's task list")
            env = self._env(index)
            obs = env.reset(self.tasks[task_id], lang=lang, split="train")
            messages = obs.as_chat()
            episodes.append(
                _Episode(
                    task=self.tasks[task_id],
                    lang=lang,
                    prompt_ids=self.chat.prompt_ids(messages),
                    messages=messages,
                    env=env,
                )
            )

        budget = self.config.max_episode_tokens
        while True:
            active = [e for e in episodes if not e.done]
            for e in active:
                if e.length() + self.config.max_new_tokens > budget:
                    e.done, e.truncated = True, True
            active = [e for e in active if not e.done]
            if not active:
                break
            samples = generator(
                [e.prompt_ids + e.completion_ids for e in active], self.config.max_new_tokens
            )
            for e, sample in zip(active, samples, strict=True):
                assert e.env is not None
                e.completion_ids += sample.token_ids
                e.env_mask += [1] * len(sample.token_ids)
                e.logprobs += sample.logprobs
                reply = str(self.tokenizer.decode(sample.token_ids, skip_special_tokens=True))
                obs, _, done, _ = e.env.step(reply)
                e.messages.append({"role": "assistant", "content": reply})
                ends_turn = (
                    bool(sample.token_ids) and sample.token_ids[-1] == self.chat.end_of_turn_id
                )
                if done:
                    e.done = True
                    if sample.finished and not ends_turn:
                        # Cut at its closing fence: close the turn (masked out), so the
                        # trainer does not count a complete reply as truncated. A reply
                        # that hit the token limit is left open: it really was truncated.
                        self._append_env(e, [self.chat.end_of_turn_id])
                    continue
                if not ends_turn:
                    # The reply was cut at its closing fence (or at the token limit), so
                    # the end-of-turn marker is inserted by the environment: masked out.
                    self._append_env(e, [self.chat.end_of_turn_id])
                self._append_env(e, self.chat.observation_ids(obs.text))
                e.messages.append({"role": "user", "content": obs.text})

        for e in episodes:
            assert e.env is not None
            e.record = e.env.episode_record()
        return episodes

    @staticmethod
    def _append_env(e: _Episode, ids: list[int]) -> None:
        e.completion_ids += ids
        e.env_mask += [0] * len(ids)
        e.logprobs += [0.0] * len(ids)

    def __call__(self, prompts: list[Any], trainer: Any) -> dict[str, Any]:
        from trl.models.utils import unwrap_model_for_generation

        generator = self.generator
        if generator is None:
            temperature = float(getattr(trainer.args, "temperature", 1.0))
            top_p = float(getattr(trainer.args, "top_p", 1.0))
            with unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator) as model:
                hf = HFGenerator(
                    lambda: model, self.tokenizer, temperature=temperature, top_p=top_p
                )
                episodes = self.play(prompts, hf)
        else:
            episodes = self.play(prompts, generator)
        return self.package(episodes, trainer)

    def package(self, episodes: list[_Episode], trainer: Any = None) -> dict[str, Any]:
        records = [e.record for e in episodes if e.record is not None]
        rewards = [r.reward_total for r in records]
        extras = [
            {"truncated": e.truncated, "model_tokens": sum(e.env_mask), "tokens": e.length()}
            for e in episodes
        ]
        if self.on_batch is not None:
            self.on_batch(records, extras, trainer)
        return {
            "prompt_ids": [e.prompt_ids for e in episodes],
            "completion_ids": [e.completion_ids for e in episodes],
            "logprobs": [e.logprobs for e in episodes],
            "env_mask": [e.env_mask for e in episodes],
            "toolwright_reward": rewards,
            "toolwright_success": [r.success for r in records],
            "toolwright_task": [json.dumps([r.task_id, r.lang]) for r in records],
        }


def toolwright_reward(
    prompts: list[Any], completions: list[Any], toolwright_reward: list[float], **_: Any
) -> list[float | None]:
    """GRPO reward function: the environment already scored each episode."""
    return [float(r) for r in toolwright_reward]
