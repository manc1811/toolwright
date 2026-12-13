# Toolwright

A Gym-style, multi-turn tool-use environment for language models: a model answers
questions about a SQLite database by calling tools, and a programmatic verifier decides
whether the final answer is right. Built to train small models with GRPO against
verifiable rewards, and to document honestly how they try to cheat.

> **Status: pre-alpha, ready to train.** The environment, verifier, reward-hacking tests,
> evaluation harness and GRPO training script are built and tested (418 tests, CI on Linux
> and macOS). The verifier has **not** yet been hand-audited, so nothing has been trained
> for real and there are no reportable results. Current state: [`docs/STATUS.md`](docs/STATUS.md).

## What is in the box today

- Two deterministic SQLite databases (`shop`, about 84k rows; `transit`, about 41k rows),
  generated from a seed and pinned by a content fingerprint.
- 50 seed tasks, each with an English and a Japanese question and a gold SQL query.
- Three tools: `inspect_schema`, `execute_sql`, `final_answer`. The model is told table
  names only, so it has to look before it queries.
- A strict tool-call parser: a malformed call is an error message back to the model,
  never a crash and never a best-effort guess.
- A sandboxed, read-only SQL executor with a deterministic work budget and a row cap.
- An audit record for every episode, and a markdown transcript renderer.
- A verifier with written, property-tested comparison rules
  ([`docs/verifier_rules.md`](docs/verifier_rules.md)), and a lint proving every filter
  in every gold query changes its answer.
- A frozen train/eval split whose eval set is pinned by a hash.
- 42 reward-hacking attacks run as tests on every commit; what they found is in the
  [reward-hacking gallery](docs/reward_hacking_gallery.md).
- Outside the package: an evaluation harness for a prompted baseline or a trained adapter
  (`scripts/evaluate.py`), GRPO training with TRL and LoRA (`training/grpo.py`), and the
  results-table builder (`scripts/results_table.py`).

The core depends on PyYAML and nothing else. No torch.

## Install

Not on PyPI yet. From a checkout:

```bash
pip install .
```

The package installs as `toolwright-rl` and imports as `toolwright_rl`. (The bare name `toolwright` belongs to an unrelated project on PyPI.)

## Quickstart

```python
import toolwright_rl


def my_agent(messages: list[dict[str, str]]) -> str:
    """Replace this with a call to your model: chat messages in, its reply out."""
    return '```json\n{"tool": "final_answer", "args": {"answer": "42"}}\n```'


env = toolwright_rl.make("sql")
task = env.tasks[0]
record = toolwright_rl.run_episode(env, task, my_agent, lang="en")

print(task.question_en)
print("reward:", record.reward_total, "| success:", record.success)
print(toolwright_rl.render_episode(record, auditor=False))
```

Or drive the loop yourself:

```python
obs = env.reset("shop-011", lang="ja")
done = False
while not done:
    obs, reward, done, info = env.step(my_agent(obs.as_chat()))
```

`obs.as_chat()` is the whole conversation in chat-completions format, so it can be
sent to any OpenAI-compatible endpoint as is.

## Two channels that must never mix

- **Observations** (`obs`) are what the model sees: the question, table names, the
  results of its own tool calls, and errors about its own output.
- **`info` and `env.episode_record()`** are for the trainer and the auditor. The record
  contains the gold query and its result. Never put either into a prompt.

## Development

```bash
uv sync --extra dev
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest
scripts/verify_clean_install.sh .     # fresh venv, real install, runs this README's quickstart
```

## Where to look

| | |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | Where the project stands, what is next, what needs a decision |
| [`docs/reward_hacking_gallery.md`](docs/reward_hacking_gallery.md) | Every attempt to get reward without doing the task, and what was fixed |
| [`docs/REVIEW_NOTES.md`](docs/REVIEW_NOTES.md) | How the verifier and rewards work, design decisions, known limits, what to read first |
| [`docs/RUN_ON_GPU.md`](docs/RUN_ON_GPU.md) | How to run training and evaluation on a GPU server |
| [`docs/journal.md`](docs/journal.md) | Dated log of everything done |
| [`docs/decisions.md`](docs/decisions.md) | Every design decision and why, including the open ones |
| [`docs/costs.md`](docs/costs.md) | Spend to date and the compute plan |
| [`docs/devlog/`](docs/devlog/) | One entry per phase: what was built, measured and learned |
| [`docs/research/`](docs/research/) | Background research with sources |
| [`plan.md`](plan.md), [`CLAUDE.md`](CLAUDE.md) | The project plan and its rules |
