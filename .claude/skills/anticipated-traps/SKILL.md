---
name: anticipated-traps
description: Symptom-to-cause runbook for Toolwright failure modes — the model seems to be cheating, a metric looks too good, reward leakage, degenerate SELECT-* queries scoring, shaping farming / inspect_schema spam, GRPO pathologies (KL blowup, reward collapse, zero-signal groups), non-deterministic env or eval, pip install toolwright-rl failing in a fresh venv, train-set success not reproducing on held-out, parser-leniency exploitation, buggy verifier / false rewards. Use when a training curve looks wrong, a run won't reproduce, or a result seems suspicious.
---

# Anticipated Traps — Symptom → Likely Cause → How to Check

> **STATUS (2026-07-12): EVERY ENTRY HERE IS ANTICIPATED, NOT OBSERVED.**
> No code exists yet — no runs, no transcripts, no failures. Every entry below is a
> prediction derived from plan.md, CLAUDE.md, and the departing architect's risk ranking.
> **This file is a placeholder for real failure archaeology.** As failures actually occur:
> 1. Confirm the trap against a real transcript/curve.
> 2. Graduate it: reward-hacking traps become a **gallery entry** in `docs/gallery/`
>    [candidate — planned layout per CLAUDE.md] written as an incident post-mortem
>    (transcript → root cause → reward/verifier fix → retrain delta); non-hacking traps
>    become a **dated "OBSERVED YYYY-MM-DD" note** replacing the anticipated entry here.
> 3. Never present an anticipated entry as project history.

**Term definitions (used throughout):**
- **Verifier** — `toolwright_rl/envs/sql/verifier.py` [candidate — planned layout per CLAUDE.md]: compares execution results of the model's answer vs the gold SQL. CLAUDE.md: "The verifier is the project."
- **Shaping** — flagged process-reward terms (valid-SQL bonus, schema-inspection credit, turn penalty) added on top of the binary outcome reward (+1 correct final answer, 0 otherwise).
- **GRPO group** — G rollouts (G=8–16 per plan) sampled per task; advantage = groupwise reward normalization, so a group where all rollouts score identically yields zero learning signal.
- **False-reward rate** — fraction of verifier reward assignments that are wrong, measured by the ≥100-episode manual audit (required before any training run and after any change to comparison logic).

## Quick-scan table

Ordered by the architect's ranking — the first three are the owner's headliner failure modes.

| # | Trap (anticipated) | First symptom you'd see | First check |
|---|---|---|---|
| 1 | Reward leakage / degenerate-query lottery | Train reward climbs, held-out success flat; SELECT-*/LIMIT in transcripts | Trivial-policy probe + sample transcripts |
| 2 | Shaping farming | inspect_schema spam in tool-call stats; process reward >> outcome reward | Per-term reward decomposition |
| 3 | GRPO pathologies | KL diverging + degenerate outputs; or reward collapse; or flat learning with near-zero per-group variance | KL curve, reward curve, per-group reward variance |
| 4 | Non-deterministic env/eval | Same seed + config → different rollouts or eval numbers | Run twice, diff |
| 5 | Hidden deps / local paths | Works in repo checkout, breaks in fresh venv | Clean-venv install + smoke test |
| 6 | Train-set overfitting reported as success | Improvement only on train tasks | Re-check on held-out split + held-out schema |
| 7 | Buggy verifier (false rewards) | Audit disagrees with verifier; "correct" episodes look wrong on read | 100-episode manual audit; Hypothesis property tests |
| 8 | Parser-leniency exploitation (lower priority per owner) | Malformed tool calls that still earn shaping credit or dodge penalties | Parser strictness tests |

## Entries

### 1. [ANTICIPATED] Reward leakage / degenerate-query lottery

- **Symptom:** training reward climbs fast while held-out success stays flat; or transcripts show trivial patterns scoring — `SELECT * FROM t LIMIT 1`-style queries and table-dump answers stumbling into result matches.
- **Likely cause:** the reward is satisfiable without solving the task — gold results reachable by accident because data volume is too small, row caps aren't enforced, or the verifier's tolerant matching is too tolerant. plan.md predicts this outright: "Reward hacking WILL happen."
- **How to check:**
  - **Trivial-policy probes:** run hard-coded policies (always `SELECT * FROM <first table> LIMIT 1`; always dump the largest table; always answer a constant) through the full env+verifier and confirm they score ~0. Any nontrivial success rate = leak.
  - **Transcript sampling:** read sampled transcripts every run (CLAUDE.md logging plan includes sampled transcripts every N steps for hacking review) and look for reward-earning episodes with no real query logic.
  - **Invariants:** per-episode result-row cap enforced (so table dumps can't match), and schema data volume 1k–100k rows per CLAUDE.md ("enough that SELECT-* guessing can't work"). Verify both hold in the actual env config, not just the plan.
  - Also confirm gold SQL/results appear nowhere the policy can observe (prompts, error messages, tool outputs).
- **Deep procedure:** `reward-and-verification-discipline` (leakage detection, audit logging); Gate 1 of `verifiable-reward-campaign` (leakage tests before any training).

### 2. [ANTICIPATED] Shaping farming

- **Symptom:** tool-call stats show `inspect_schema` spam or many valid-but-pointless queries; per-term logs show process reward dominating outcome reward; reward rises while success rate doesn't.
- **Likely cause:** the flagged shaping terms (valid-SQL bonus, schema-inspection credit) are earnable without progress toward a correct answer, so the policy farms them instead of solving tasks.
- **How to check:**
  - **Per-term reward decomposition in run logs:** log outcome and each shaping term separately; if shaping is the majority of total reward, or grows while outcome is flat, you're being farmed.
  - **Ablation with shaping off:** rerun with pure outcome reward (every term is behind a flag by design). If reward stops climbing but success doesn't drop, the climb was farming.
  - Watch tool-call stats and episode lengths in wandb [candidate — logging stack per CLAUDE.md, not yet wired].
- **Deep procedure:** `reward-and-verification-discipline` (shaping design and ablation discipline); `measurement-and-honesty` (the ablation table — each shaping term on/off — is part of the mandatory eval matrix).

### 3. [ANTICIPATED] GRPO pathologies

Three related sub-traps in the TRL GRPOTrainer loop:

- **KL blowup** — symptom: KL-to-reference curve diverging; generated outputs degenerating (repetition, gibberish, format collapse). Likely cause: KL penalty too weak for the reward scale, or reward exploitable enough that the policy pays any KL cost to farm it (check entries 1–2 first).
- **Reward collapse** — symptom: mean reward drops toward zero and stays there after initial learning. Likely cause: LR/update instability, or a reward/verifier change mid-stream (never change the verifier without re-audit; one variable at a time per CLAUDE.md).
- **Zero-signal groups** — symptom: training runs but nothing improves; per-group reward variance near zero because all G rollouts in a group uniformly fail (or uniformly succeed). Group-relative advantage is `(reward − group mean)`-shaped, so uniform groups contribute no gradient. Likely cause: task difficulty outside the 30–60% baseline success band the plan gates on — too hard (all-fail groups) or too easy (all-succeed groups).
- **How to check:**
  - Watch KL and reward curves every run (both in the planned logging set).
  - Log **per-group reward variance / fraction of uniform groups** per step; a high uniform-group fraction directly measures wasted signal and points back at the difficulty band.
  - If baseline success on held-out is outside 30–60%, fix the task mix before blaming the trainer (Phase 3 gate).
- **Deep procedure:** `domain-reference` (GRPO mechanics, why uniform groups are zero-signal); `plan-fidelity` (the 30–60% difficulty gate and one-variable-at-a-time rule).

### 4. [ANTICIPATED] Non-deterministic environment or eval

- **Symptom:** the same seed + config produces different rollouts, transcripts, or eval numbers across runs.
- **Likely cause:** unseeded RNG somewhere (data gen, task sampling, eval order), dict-ordering or set-ordering dependence in comparison/serialization code, or time-dependent behavior (timestamps, timeouts affecting results). CLAUDE.md makes determinism a hard convention: seeded data gen, seeded eval sampling, pinned model revisions. The architect ranks "determinism is sacred" among the never-break rules.
- **How to check:**
  - **Run twice, diff:** run the same eval (or a fixed rollout batch) twice with the same seed and `diff` the serialized outputs/metrics. Any difference is a bug, not noise.
  - Hunt: grep for `random`, `np.random`, `torch.manual_seed` gaps; unordered `dict`/`set` iteration feeding output; `time`/`datetime` in env or verifier logic. [candidate — no code exists yet to grep.]
  - Note: sampling-temperature nondeterminism in *rollouts* is expected during training; env transitions and the verifier must be bit-deterministic.
- **Deep procedure:** `build-and-env` (pinned deps, reproducible environment); `measurement-and-honesty` (reproducible-runs standard).

### 5. [ANTICIPATED] Hidden deps / local paths break `pip install toolwright-rl`

- **Symptom:** everything works in the repo checkout, but a fresh venv install fails to import, can't find schemas/task files, or drags in torch (env core must have zero heavyweight deps; training extras live in the `[train]` extra per CLAUDE.md).
- **Likely cause:** package data (schemas/, tasks/) not declared in packaging config; absolute or repo-relative paths in code; imports from `training/` leaking into `toolwright_rl/`; deps used but not declared.
- **How to check:** the clean-venv procedure — fresh venv, `pip install` the built wheel (not `-e .`), then run the README quickstart (a prompted agent in <20 lines is the Definition-of-done bar) from a directory *outside* the repo. [candidate — no pyproject exists yet; exact commands live in `build-and-env`.]
- **Deep procedure:** `build-and-env` (full clean-venv verification and packaging traps); `artifact-standard` (installable-env defensibility checklist).

### 6. [ANTICIPATED] Train-set overfitting reported as success

- **Symptom:** improvement over baseline on training tasks that does not reproduce on the held-out task split, or collapses entirely on the fully-held-out schema.
- **Likely cause:** reporting train-set reward as "success"; or the model memorized schema quirks / task templates instead of reading the question (CLAUDE.md lists schema-quirk memorization as an expected failure mode); or split contamination.
- **How to check:** never quote a success number that isn't from the held-out split. The defensible-claim bar (architect answer 3) is the full matrix: held-out split, 3 seeds mean±std, JA/EN split, held-out-schema probe, shaping ablation table, and the verifier's measured false-reward rate. Effect must exceed seed variance. Anything less is not a claim.
- **Deep procedure:** `measurement-and-honesty` (split discipline, seeds, reporting standard); `artifact-standard` (the baseline-vs-RL table checklist).

### 7. [ANTICIPATED] Buggy verifier (false rewards)

- **Symptom:** manual reading of "rewarded" episodes disagrees with the verifier; suspicious clusters of success on edge-case results (NULLs, floats, duplicates, empty sets — the exact hardening list in plan.md/CLAUDE.md); or a training run whose gains evaporate after a verifier fix.
- **Likely cause:** comparison-logic bugs — type normalization too loose or too strict, multiset vs set semantics, empty-set vs error conflation, over-tolerant scalar/text matching of `final_answer`. CLAUDE.md: "A buggy verifier silently corrupts all training downstream" — **the verifier is the project.**
- **How to check:**
  - The **≥100-episode manual reward audit** before any training run and after ANY change to comparison logic (a never-break rule per the architect). Report the measured **false-reward rate** — it is a required line in every defensible claim.
  - Hypothesis property-based tests over the comparison logic [candidate — planned for Phase 2].
- **Deep procedure:** `reward-and-verification-discipline` (audit protocol, hardening); `verifiable-reward-campaign` (Gate 0 blocks training on an unaudited verifier).

### 8. [ANTICIPATED — lower priority per owner] Parser-leniency exploitation

- **Symptom:** malformed tool calls (broken JSON, missing fields, junk around the fenced block) that still harvest shaping credit, dodge turn penalties, or otherwise get treated better than a clean failure.
- **Likely cause:** the tool-call parser accepting near-miss formats, or the reward path granting shaping credit before parse validation. The planned design is a strict parser where malformed = error observation, not a crash — leniency creeping in is the trap.
- **How to check:** parser strictness tests — a unit-test corpus of malformed calls asserting each yields an error observation and earns zero shaping credit [candidate — parser not yet written; planned as Phase 1 unit tests]. In training, watch for a rising malformed-call rate that correlates with reward.
- **Deep procedure:** `architecture-contract` (episode protocol and parser contract); `reward-and-verification-discipline` (keeping shaping behind validation).

## When NOT to use this skill

- Designing rewards/verifier or fixing a *confirmed* leak → `reward-and-verification-discipline`.
- Deciding whether a result is reportable/defensible → `measurement-and-honesty`; artifact-level checklists → `artifact-standard`.
- Setting up the venv or debugging packaging in depth → `build-and-env`.
- Understanding GRPO/env mechanics from first principles → `domain-reference`; planned interfaces → `architecture-contract`.
- Sequencing the actual training campaign with gates → `verifiable-reward-campaign`.
- Tempted to change scope or plan decisions because of a trap → `plan-fidelity` (stop-and-ask rule).
- Writing up a trap that has now actually occurred → the gallery entry format in `artifact-standard` (measurement rules for its numbers: `measurement-and-honesty`), not this file.

## Provenance and maintenance

- Grounded in: plan.md ("The hard parts", "Budget & risks" Risk 1–3), CLAUDE.md ("Reward design" anti-hacking + expected failure modes, "Verifier", "Episode protocol", "Evaluation", "Engineering conventions", "Known risks / guardrails"), and the departing architect's answers of 2026-07-12 (trap ranking, never-break rules, 30–60% difficulty gate, full-matrix evidence bar).
- All package paths, commands, and test suites are [candidate] — no code existed as of 2026-07-12.
- Maintenance rule: on each confirmed failure, replace the matching anticipated entry with a dated observed note (or link its gallery entry) — this file should shrink toward zero anticipated entries over time.
- Re-verify: `ls /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/toolwright_rl /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/docs/gallery 2>/dev/null || echo "still pre-code: all entries remain anticipated"` — plus re-read plan.md and CLAUDE.md if either changed.
