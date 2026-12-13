# Review notes: the 2026-10-22 build

What was built on the night of 2026-10-22 to make the project "ready to train", how the
rewards and the verifier work, which design choices were made and what was rejected,
what is still weak, and the order to read the changed files in. Written to be defended
in an interview: every claim points at a file, a test, or a saved run.

## 1. Where things stand

| | State |
|---|---|
| Environment and tasks | 50 tasks (English and Japanese) on 2 schemas. A predicate-drop lint passes on all 116 filters. Frozen as split `v0.1-dev` (30 train, 20 eval) with a recorded eval-set hash |
| Verifier | Version 0.2.0, the approved rule table, property-tested and mutation-checked. **Not hand-audited** |
| Rewards | Outcome plus three optional shaping terms. Two hacks fixed, one known vulnerability guarded and monitored |
| Reward-hacking gallery | [`reward_hacking_gallery.md`](reward_hacking_gallery.md): 42 attacks, about 30,000 episodes, before and after the fixes |
| Baseline | Qwen2.5-1.5B-Instruct on Apple MPS, on the 20-task eval split: see [`runs.md`](runs.md). A pilot, not a reported number |
| Training | GRPO script with configs, logging, checkpointing, resume, clean time limits. Smoke-tested on CPU with a tiny model (2 steps, interrupt, resume) and on MPS with Qwen2.5-0.5B (3 steps; every reward 0 at that size, so the loop is proven, learning is not) |
| GPU run | Reduced to commands in [`RUN_ON_GPU.md`](RUN_ON_GPU.md). Never run on a GPU |

Two gates remain that only the owner can clear: the 100-episode hand audit of the
verifier, and a native reading of the Japanese questions. The training script enforces
the first.

## 2. How the verifier works

File: [`toolwright_rl/envs/sql/verifier.py`](../toolwright_rl/envs/sql/verifier.py). Rules:
[`verifier_rules.md`](verifier_rules.md).

The model ends an episode with `final_answer(answer)`, one string.

1. **Which kind of answer.** If the string starts with `SELECT` or `WITH` (after
   comments), it is a query; otherwise it is a value.
2. **Turn it into a result set.** A query runs in the same read-only sandbox as every
   other query, with a 100-row ceiling. A value is parsed strictly: valid JSON is read
   as JSON (a scalar is one cell, a list is a column, a list of lists is a table); any
   other text is a single text cell. Nothing is pulled out of prose.
3. **Compare with the gold result**, using one comparator for both kinds:
   - column count must match; column names are ignored;
   - rows compare as a multiset (duplicates count), or in order if the gold query has a
     top-level `ORDER BY`;
   - each cell compares by rules the **gold** cell decides: NULL only equals NULL;
     booleans are never numbers; numbers compare exactly, with a 1e-9 tolerance only if
     the gold cell is a float; text that is a plain decimal number counts as that
     number; text is compared after Unicode NFKC and trimming, and nothing else is
     folded; a gold ISO date accepts four written forms and no others.
4. **Never reveal anything.** The model always sees the same sentence after
   `final_answer`, right or wrong, so the final reply is not an oracle.

Why one comparator: two paths (strict for SQL, fuzzy for values) would mean two sets of
rules to test and audit, and the looser one would be where hacks go.

How it is tested: one example test per rule; Hypothesis property tests (changing a
cell, adding, removing or duplicating a row, adding a column, or swapping columns breaks
a match; permuting rows, NFKC rewrites and retyping numbers keep one; the comparator
never raises); and a mutation check, where four deliberate bugs were injected one at a
time and each was caught.

## 3. How the rewards work

File: [`toolwright_rl/core/reward.py`](../toolwright_rl/core/reward.py), applied in
[`toolwright_rl/core/env.py`](../toolwright_rl/core/env.py).

| Term | Pays | Default |
|---|---|---|
| Outcome | 1 if the verifier says correct, else 0 | always on |
| Valid-SQL bonus | once per episode, for the first query that runs without error | 0 (off) |
| Schema-inspection credit | once, for a successful `inspect_schema` before any query | 0 (off) |
| Turn penalty | per turn used, charged only on a successful episode | 0 (off) |

**Success is the outcome term alone**, everywhere: in the record, in the metrics, in the
table. Total reward is never reported as success.

**Dominance rule.** `RewardConfig.check_success_dominates` refuses any config in which
the best possible failing episode (both one-off shaping payments) could score as much as
the worst possible success (1 minus the turn penalty for every turn).

**What the adversarial tests found** ([`reward_hacking_gallery.md`](reward_hacking_gallery.md)):

| Case | Found | Outcome |
|---|---|---|
| 0 | 7 gold-query filters did no work on the data, so a model could ignore part of the question | Fixed by rewriting 6 tasks; the lint keeps it fixed |
| 1 | 9 tasks have small-count answers a constant guess hits | Known vulnerability KV-1: cannot grow, flagged in every episode |
| 2 | The valid-SQL bonus could be farmed by repeating `SELECT 1` | Fixed: once per episode |
| 3 | With a 0.2 bonus a failing episode out-scored a correct one | Fixed: dominance rule |
| 4 | The turn penalty made giving up at once score higher than trying and failing | Fixed: penalty on success only |
| 5 | A harness bug reported a false hack | Attack corrected; the answer was right |

## 4. Key decisions, and what was rejected

| Decision | Rejected, and why |
|---|---|
| One comparator, gold-driven tolerances | A second fuzzy path for values (a second audit surface, where hacks would go). Symmetric tolerances (an answer could choose its own leniency) |
| Strict value parsing: JSON or one text cell | "First number in the text", substring matching, unit stripping: each lets a list of candidates or a padded answer pass |
| Predicate-drop lint on gold queries | Trusting task authoring. It found 7 dead filters in tasks that had passed every other check |
| Split by task, not by (task, language) | Per-row splits put the translation of an eval question into training |
| Eval-set hash in the manifest *and* in a test | A single record that one edit could update silently |
| Fixing the turn penalty by charging it on success only | Dropping the term (the plan asks for efficiency pressure); keeping it on failures (it pays the model to give up) |
| KV-1 guarded, not fixed tonight | Rewriting 18% of the suite in one night; it belongs with the 300+ suite and its new freeze |
| TRL `rollout_func` with our own episode loop | TRL's native tool loop: uses Qwen's own tool syntax and silently ends an episode on a malformed call, which would remove the error-message contract and with it a whole class of behaviour to study |
| Append tokens exactly as sampled; mask environment tokens | Re-tokenising the conversation text each turn: the trainer could score tokens slightly different from those sampled |
| transformers `generate` for rollouts on both machines | vLLM: faster, but untestable on the Mac; an untested fast path is worse than a tested slow one for a first run |
| `beta 0.04` KL penalty | TRL's default of no KL: the plan names a KL penalty, and with LoRA it costs no extra weight memory |
| Training refuses an unaudited verifier; override stamps the run non-reportable | Trusting people to remember the rule |
| Results table: seeds' mean ± std **and** a paired bootstrap interval over tasks | Seed spread alone (ignores that 20 tasks is very few); a t-test over 3 seeds |
| Baseline and RL evaluated by the same script, same base model, same split | Separate scripts, which could differ in prompt or decoding |
| Baseline numbers on the Mac labelled as a pilot | Reporting them: they are MPS, not the GPU build, on 20 tasks, with an unaudited verifier |

## 5. Known limitations

- **The verifier is not hand-audited.** Nothing trained against it can be reported until
  the 100-episode audit is done. The property tests cannot find a rule that is wrong in
  the same way as the test that checks it.
- **20 eval tasks.** One task moves the success rate by 2.5 points. The pilot baseline is
  for checking the pipeline only.
- **KV-1:** 9 of 50 tasks are guessable with a small integer.
- **The Japanese questions are unreviewed.** Separately, in a 3-episode development
  pilot on a train task (`transit-011`, not saved), the model wrote the line name 松台線
  with the Simplified Chinese 线, so its query matched nothing. It did not happen in any
  of the 40 saved eval episodes. Worth watching in the JA/EN analysis.
- **The baseline prompt is untuned.** The plan requires a strong baseline. Tuning must
  happen on train tasks only, before the Phase 3 freeze.
- **The GRPO script has never run on a GPU**, nor with the 1.5B model; memory and time on
  the GPU are estimates. Verified: CPU with a tiny random model, and MPS with
  Qwen2.5-0.5B, where no reward was ever non-zero, so no gradient from the outcome
  reward has been observed yet.
- **No vLLM backend**, so rollouts are slower than they could be.
- **Arguments may not contain three backticks** (refused as a malformed call; found by
  Hypothesis tonight, now a tested rule).
- **The adversarial tests only cover attacks that were thought of.** The training logs
  carry red-flag metrics and transcripts for that reason.
- **The skill files in `.claude/skills/`** were written before any code existed and
  still say so; they were not updated tonight.

## 6. Files changed tonight, in reading order

Read top to bottom; each builds on the ones before. Commits are in `git log`, oldest
first, one concern per commit.

| # | File | What to look for |
|---|---|---|
| 1 | [`docs/verifier_rules.md`](verifier_rules.md) | The rules, in plain English, with what each one errs toward |
| 2 | [`toolwright_rl/envs/sql/verifier.py`](../toolwright_rl/envs/sql/verifier.py) | `cell_equal` (gold-driven rules), `compare_rows` (multiset by hashing, or by matching when tolerances apply), `parse_value_answer`, `verify` |
| 3 | [`tests/test_verifier.py`](../tests/test_verifier.py), [`tests/test_verifier_properties.py`](../tests/test_verifier_properties.py) | One test per rule; the metamorphic properties |
| 4 | [`toolwright_rl/envs/sql/lint.py`](../toolwright_rl/envs/sql/lint.py), [`tests/test_lint.py`](../tests/test_lint.py) | Dropping each filter to prove it matters |
| 5 | [`toolwright_rl/envs/sql/tasks/shop.yaml`](../toolwright_rl/envs/sql/tasks/shop.yaml), [`transit.yaml`](../toolwright_rl/envs/sql/tasks/transit.yaml) | The six rewritten tasks (`git show 762df40`) |
| 6 | [`toolwright_rl/envs/sql/splits/__init__.py`](../toolwright_rl/envs/sql/splits/__init__.py), [`splits/v0.1-dev.json`](../toolwright_rl/envs/sql/splits/v0.1-dev.json), [`tests/test_splits.py`](../tests/test_splits.py), [`scripts/freeze_split.py`](../scripts/freeze_split.py) | Stratified split, content hash, drift detection |
| 7 | [`toolwright_rl/core/reward.py`](../toolwright_rl/core/reward.py), [`toolwright_rl/core/env.py`](../toolwright_rl/core/env.py) | The two reward fixes and the dominance rule (`git show 850313d`) |
| 8 | [`eval/hacking.py`](../eval/hacking.py) | The attack catalogue and the checks |
| 9 | [`tests/test_reward_hacking.py`](../tests/test_reward_hacking.py), [`tests/test_tasks.py`](../tests/test_tasks.py) (KV-1 guard) | Regression tests |
| 10 | [`docs/reward_hacking_gallery.md`](reward_hacking_gallery.md), [`docs/hacking/`](hacking/), [`scripts/reward_hacking_report.py`](../scripts/reward_hacking_report.py) | The headline artifact and its raw data |
| 11 | [`eval/metrics.py`](../eval/metrics.py) | Per-episode metrics, the suspected-guess flag |
| 12 | [`eval/prompting.py`](../eval/prompting.py), [`eval/hf_model.py`](../eval/hf_model.py), [`scripts/evaluate.py`](../scripts/evaluate.py) | The baseline prompt, the model wrapper, the resumable evaluation runner |
| 13 | [`results/`](../results/) | The pilot baseline's raw episodes and metrics |
| 14 | [`training/rollout.py`](../training/rollout.py), [`tests/test_rollout.py`](../tests/test_rollout.py) | The token bookkeeping: `play`, `HFGenerator`, `_StopTracker`, `env_mask` |
| 15 | [`training/grpo.py`](../training/grpo.py), [`training/tracking.py`](../training/tracking.py) | Config, verifier gate, logging, checkpoint, resume, clean stops |
| 16 | [`training/configs/`](../training/configs/), [`tests/test_configs.py`](../tests/test_configs.py), [`tests/test_grpo_smoke.py`](../tests/test_grpo_smoke.py) | The four configs; the end-to-end smoke test |
| 17 | [`scripts/results_table.py`](../scripts/results_table.py), [`tests/test_results_table.py`](../tests/test_results_table.py) | How the final table is built and what it refuses |
| 18 | [`docs/RUN_ON_GPU.md`](RUN_ON_GPU.md) | The GPU runbook |
| 19 | [`docs/decisions.md`](decisions.md) (D-28 to D-39), [`pyproject.toml`](../pyproject.toml) (`[train]` and `[gpu]` extras) | The record of what was decided |
