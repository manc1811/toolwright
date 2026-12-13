# Journal

A dated, append-only log of what was done, in order. Newest session last.
For the current state read [`STATUS.md`](STATUS.md); for why things are the way they are read [`decisions.md`](decisions.md).

The project was called ToolGym until 2026-12-13, when it was renamed Toolwright (package `toolwright_rl`, decision D-40). Entries written before then use the old names, including paths under `toolgym/`, which is now `toolwright_rl/`.

---

## 2026-10-03: project selected; Phases 0 and 1 built

**Who:** Mansi, with AI-assisted development and three research agents.
**Machine:** MacBook Air M2, 8 GB RAM, about 14 GB free disk, no NVIDIA GPU.
**Money spent:** $0.

### 1. Choosing the project

Read all four portfolio plans (Inferno, Kikoe, Soro, ToolGym) and the résumé, and checked the machine.
ToolGym was chosen because its first three phases need no GPU, its GPU work is batch jobs that suit hourly rental, and the environment is a publishable artifact before any training happens. Inferno and Kikoe need a 24 GB NVIDIA card for nearly everything that matters; Soro's headline artifacts only appear in its last phases.

### 2. Research, by three subagents in parallel

| Subagent | Question | Output | Headline |
|---|---|---|---|
| Compute cost | Cheapest realistic GPU route | [`research/compute-cost.md`](research/compute-cost.md) | About $15-45 total. Rent an RTX A5000 ($0.16/h) or 3090 ($0.22/h) for reported runs; develop on the Mac. Free T4s cannot run the planned bf16 config |
| Training stack | State of TRL, vLLM, licences, the name | [`research/training-stack.md`](research/training-stack.md) | TRL now does multi-turn natively, but not in ToolGym's tool-call format. Spider/BIRD are share-alike. "ToolGym" is already used elsewhere |
| Design brainstorm | Schemas, task design, leakage, what will go wrong | [`research/design-brainstorm.md`](research/design-brainstorm.md) | Build `shop` then `transit`. A list of 9 items needing sign-off and 10 open questions |

Each report ends with a list of what it could not confirm from a live source.

### 3. Phase 0: scaffold

- Read all nine project skills first (plan-fidelity, architecture-contract, and the rest).
- `pyproject.toml` (hatchling), `uv.lock`, ruff, mypy strict, pytest with Hypothesis.
- Package layout as the architecture contract specifies: `toolgym/{core,envs/sql,render}`, with `training/` and `eval/` outside the package.
- `.github/workflows/ci.yml`: Linux and macOS, Python 3.11 to 3.13, plus a clean-install job. Not yet run (no remote).
- `[train]` extra added and locked: trl 1.14.1, vllm 0.30.0, torch 2.13.0, transformers 5.18.0, peft 0.21.2, wandb 0.30.0. Resolved only; never installed.
- `training/tracking.py`: run tracker (local JSONL always, wandb opt-in).

### 4. Phase 1: environment core

Built, in this order:

1. `core/tools.py`: the three tools and the strict parser.
2. `envs/sql/executor.py`: the read-only sandbox.
3. `envs/sql/datagen.py`, `database.py`: deterministic randomness, database build, content fingerprint.
4. `core/reward.py`, `core/episode.py`: reward flags, typed messages, the audit record.
5. `envs/sql/verifier.py`: the strict placeholder, marked unaudited.
6. `core/env.py`: `reset` / `step`, and `run_episode`.
7. `render/markdown.py`: transcripts with an auditor section.
8. `envs/sql/schemas/shop.py` and `transit.py`: generators, after the brainstorm report came back.
9. `envs/sql/tasks/shop.yaml` and `transit.yaml`: 25 tasks each, English and Japanese.
10. Tests for all of it, then the README quickstart and `scripts/verify_clean_install.sh`.

### 5. Things that went wrong and what was done

| What happened | What it was | Fix |
|---|---|---|
| A test asserting "the same query costs the same work every time" failed: 77,000 / 78,000 / 77,000 steps | SQLite aligns its progress callback to a prepared statement's running step total, and Python reuses prepared statements. A reused statement was cut off at a different point than a fresh one | Statement cache turned off in the executor. Counts are now identical within and across connections |
| Probing showed `SELECT date('now')` and `CURRENT_TIMESTAMP` run happily | Same query, different rows on different days | Clock references are refused with a message telling the model to use the dates in the data |
| `WITH x AS (SELECT 1) DELETE FROM ...` starts with `WITH` | A prefix whitelist alone would let it through | Already covered by the authorizer and the read-only connection; a test now pins it |
| Two tests failed on the first full run | Test bugs: one matched "LIMIT" inside `limited_express`; one checked sentence endings too crudely | Fixed the tests |
| Six type errors in the generators | Loop variables reused with different types | Renamed. The data fingerprints did not move, confirming the change was cosmetic |

### 6. Measurements taken (all reproducible from the test suite)

| What | Result | Where |
|---|---|---|
| Tests | 290 pass | `uv run pytest` |
| Cross-version data determinism | Same fingerprints on Python 3.11.16, 3.12.3, 3.13.15; SQLite 3.45.1 and 3.53.1 | `tests/test_data.py` |
| Database build time | Both in about 0.5 s | `python -m toolgym.envs.sql.database` |
| Data volume | `shop` 84,432 rows; `transit` 41,034 rows | `tests/test_data.py` |
| Oracle (submits gold SQL) | 100 of 100 episodes rewarded | `tests/test_leakage.py` |
| Eleven question-blind policies | 0 of 1,100 episodes rewarded | `tests/test_leakage.py` |
| Most expensive gold query | 2.61 million steps of a 50 million budget (`shop-025`) | `tests/test_tasks.py` |
| Clean install | Passes; installs only PyYAML; quickstart is 10 lines | `scripts/verify_clean_install.sh` |

### 7. Left as it is

- git repository initialised; **nothing committed** (waiting to be asked).
- No `LICENSE` file (decision O-3).
- No accounts created anywhere. No money spent.
- The skill library's `[candidate]` labels were not rewritten. Only `build-and-env/scripts/verify_clean_venv.sh` was changed, to call the real script.

---

## 2026-10-17: compute plan changed to a GPU server

**Money spent:** $0.

- **New compute plan:** the Mac for everything without a GPU; a Linux NVIDIA GPU server for every GPU job, including reported runs; paid rental only as a fallback. Expected spend goes from about $15-45 to $0. Updated in [`costs.md`](costs.md), decision D-27 in [`decisions.md`](decisions.md), and [`STATUS.md`](STATUS.md).
- **Unchanged:** model size and memory budget (Qwen2.5-1.5B, LoRA, must fit 24 GB), whatever card the server has. The plan's scope does not grow because bigger hardware is available.
- **New requirement:** GPU time comes in fixed windows, so training and eval scripts must checkpoint and resume. Reported Phase 6 runs should all use one GPU model.
- **Opened decision O-12:** the GPU model, software setup, job length, and remote access.
- No code changed.

---

## 2026-10-22: "ready to train" (Steps 2-5 of the night's plan)

**Who:** Mansi, with AI-assisted development; plan approved at the start of the session. **Machine:** the M2 Air (8 GB). **Money spent:** $0.

Decided at plan approval: O-1 (verifier rules: the brainstorm table), O-2 (`rollout_func`), O-8 (run a pilot), O-9 (`beta 0.04`), dev-freeze the 50 tasks, fix demonstrated shaping hacks, transformers generation on both machines. Recorded as D-28 to D-39 in [`decisions.md`](decisions.md).

### What was built, in commit order

| Commit | What |
|---|---|
| `ad93244`, `da6eaac` | The existing Phases 0-1, committed as they were (the repo had no commits) |
| `fe8e3e6` | Verifier 0.2.0 with the approved rules, example and property tests, [`verifier_rules.md`](verifier_rules.md) |
| `7756531` | `[train]` extra installable on the Mac; vLLM moved to a `[gpu]` extra |
| `762df40` | Predicate-drop lint; seven dead filters fixed by rewriting six tasks |
| `1ede30d` | Split `v0.1-dev` frozen with an eval-set hash |
| `d2e6961`, `850313d`, `d439e3a`, `a0aeac2` | Reward-hacking harness, results before fixes, two fixes, regression tests, gallery |
| `68476e2` | Evaluation harness (baseline and RL) |
| `af2a8cf` | A latent parser property test made honest |
| `b5b8135`, `a2f2122`, `2c3ad53`, `5776a5a` | Resumable tracker, GRPO rollout, training script and configs, results-table builder |
| `201b270` | Pilot baseline results |

### Things that went wrong or surprised

| What | Finding | Action |
|---|---|---|
| Predicate-drop lint on the seed tasks | 7 of 116 filters changed nothing: every "in 2024" upper bound (the data ends in December 2024), and both bounds of `shop-006` (order growth makes the busiest month of 2024 the busiest overall) | Six tasks rewritten; the lint is now a test |
| First run of the hacking harness | `lenient-near-miss-numbers` "worked" 72 times; every case was a correct answer with a trailing space, which rule T1 accepts on purpose | The attack was wrong, not the verifier; fixed before recording results (gallery case 5) |
| First dominance check | Compared failures with the *best* honest success; should be the *worst* | Fixed before recording results |
| Attack results | Valid-SQL bonus farmable; a 0.2 bonus let failure out-score success; turn penalty rewarded giving up; 9 tasks guessable | Three fixed, one guarded (KV-1) |
| An existing test had been showing the farming hack | `test_success_is_the_outcome_term_never_shaping` asserted only that success stayed false while a failing episode earned 2.5 | Now asserts 0.5 |
| Hypothesis, full suite | A Phase 1 parser property test was false for arguments containing three backticks | Kept the parser strict; made it a tested rule (D-39) |
| CI simulation (dev extra only) | Strict mypy failed where torch was absent | mypy overrides for the train stack; checked in a dev-only venv |
| Baseline under memory pressure | Episodes took 0.5-7 minutes when tests ran alongside the 1.5B model on 8 GB | Heavy jobs run one at a time |
| Review-notes draft | I attributed a Simplified-Chinese character error to the saved eval run; it occurred only in an unsaved pilot | Corrected before commit |

### Measurements (all reproducible from saved files or tests)

| What | Result | Where |
|---|---|---|
| Tests | 418 pass (plus 1 skip that needs wandb absent) | `uv run pytest` |
| Hacking suite after fixes | 42 attacks, 30,495 episodes; only the constant guess works, on the 9 KV-1 tasks | [`hacking/after.json`](hacking/after.json) |
| Pilot baseline, Qwen2.5-1.5B, MPS | 14/40 (35%), EN 8/20, JA 6/20, 95% interval 22-50% | [`results/`](../results/), [`runs.md`](runs.md) |
| Qwen2.5-1.5B on MPS, bf16 | 3.09 GB loaded; about 12 tokens/s for one sequence once warm | development measurement |
| GRPO smoke, tiny model, CPU | 2 steps, interrupt and resume, about 2.5 minutes for the 3 smoke tests | `tests/test_grpo_smoke.py` |
| GRPO smoke, Qwen2.5-0.5B, MPS | 3 steps, 155 / 91 / 108 s per step; every reward 0 (81-94% malformed replies), zero-signal rate 1.0 | [`runs.md`](runs.md) |

Two fixes came out of reading the 0.5B run: rollout metrics were labelled one step early
(now labelled with the optimizer step they feed), and TRL counted a final reply cut at
its closing fence as truncated (now closed with a masked end-of-turn token; a reply that
really hit the token limit is still counted).
