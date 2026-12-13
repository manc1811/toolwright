---
name: verifiable-reward-campaign
description: Decision-gated campaign plan for the whole reward-hardening arc — the sequencer for Toolwright training. Run this when you are about to start a GRPO run, wondering "can I train yet", "which gate am I at", "what must be true before the next run", when a training gate fails and you need the branch to take, or when a reward-hacking transcript must be captured at the right point in the loop. Covers Gate 0 verifier audit, Gate 1 leakage probes, Gate 2 baseline banding (30–60%), Gate 3 first-run expectations, Gate 4 reward iteration, and Gate 5 the honest final claim with 3 seeds.
---

# Verifiable-Reward Campaign Plan

An executable, decision-gated runbook for taking Toolwright from "verifier exists" to "defensible baseline-vs-RL claim" without ever training against a gamed or leaky reward. Work the gates **in order**. A gate is passed only when its exit condition is met and recorded; nothing downstream starts early.

**Project state (2026-07-12): NO code exists yet.** Every command below is **[candidate]** — a planned invocation consistent with CLAUDE.md's planned layout, not a verified one. Every expected number comes from the plan's stated targets, never from measurement (none exist). Every failure mode is an **anticipated trap**, not observed history. When code lands, replace [candidate] commands with real ones and keep this file current.

**Definitions (used throughout):**
- **Verifier** — `toolwright_rl/envs/sql/verifier.py` (planned layout per CLAUDE.md): compares execution results of the model's answer vs the gold SQL. Never string-matches SQL text.
- **False-reward rate** — fraction of episodes where the verifier assigns reward the gold answer does not deserve (either direction), measured by the 100-episode manual audit.
- **Leakage** — any way a policy can earn reward without actually solving the task (verifier bug, degenerate-query lottery, gold results observable, parser leniency).
- **Trivial-policy probe** — a hand-scripted non-learning "policy" that plays one degenerate strategy; used to measure how much reward that strategy leaks.
- **Banding** — the plan's requirement that the strong prompted baseline lands at 30–60% success on held-out tasks, so RL has headroom by design.
- **Gallery entry** — an incident post-mortem in `docs/gallery/`: transcript → root cause → reward/verifier fix → retrain delta. The project's most senior artifact.

## When NOT to use this skill

| You actually want | Use instead |
|---|---|
| The mechanics of reward design, leakage detection technique, audit logging in depth | `reward-and-verification-discipline` (the crux skill — this campaign sequences it, that skill explains it) |
| The exact defensibility checklist for the gallery / table / package, with worked examples | `artifact-standard` |
| Symptom → cause lookup for a specific weird behavior | `anticipated-traps` |
| Seeds, reporting rules, "never report train reward" rationale | `measurement-and-honesty` |
| Env API / verifier / trainer structure and interfaces | `architecture-contract` |
| Whether a tempting deviation from the plan is allowed at all | `plan-fidelity` |
| GRPO concepts (group-relative advantage, KL penalty) as background | `domain-reference` |
| Setting up the venv / pinned deps to run anything here | `build-and-env` |

This skill is the **sequencer**: which gate you are at, what must be true to proceed, and what branch to take when it isn't.

---

## Gate 0 — Verifier trust (NOTHING trains before this)

Architect answer 2, discipline rule 1: **never launch a training run against a verifier version that hasn't passed the 100-episode manual reward audit; re-audit after ANY change to comparison logic.** A buggy verifier silently corrupts all training downstream (CLAUDE.md: "The verifier is the project").

**Entry criteria:** Phase 2 (per CLAUDE.md) verifier comparison logic implemented; Hypothesis property tests written over it; task suite large enough to sample audit episodes from.

**Actions:**
1. Run property tests: `pytest toolwright_rl/envs/sql/ -k verifier` **[candidate]** — Hypothesis suite over result-set comparison: order-insensitivity (order-sensitive iff gold has ORDER BY), int/float/decimal and date normalization, NULL semantics, duplicate-row multiset semantics, empty-set vs error distinction (all per CLAUDE.md verifier spec).
2. Run the scripted audit helper (CLAUDE.md Phase 2 names one) over ≥100 episodes: `python -m eval.reward_audit --n 100` **[candidate — command name per `reward-and-verification-discipline` §4]**. Hand-check each reward assignment against the transcript and gold execution.
3. Compute and record the **false-reward rate** — this exact number later ships in the final report (architect answer #3 makes it part of the minimum evidence bar).
4. Fix every discrepancy found; if any fix touches comparison logic, the audit count resets — re-run the full 100.

**EXPECTED observations:** property tests green; audit completed with every disagreement resolved or explained; a measured false-reward rate written down (no target number exists in the plan — record whatever you measure, honestly).

**Branch conditions:**
- Property tests red → fix comparison logic, re-run. Do not proceed on a skipped/xfailed comparison test.
- Audit finds false rewards → fix, then **restart the 100-episode audit** on the new verifier version.
- Tempted to "audit later, train now" → hard stop. This is the first of the architect's four confirmed never-break rules.

**Exit condition:** tests green + 100-episode audit done + false-reward rate recorded against a frozen verifier version. Only now may anything downstream consume rewards.

---

## Gate 1 — Leakage probes (before ANY training)

Cheap, scripted trivial policies played against the frozen env. If a policy that cannot possibly be "solving" tasks earns reward, the reward is leaky and RL will find the leak far faster than you will.

**Entry criteria:** Gate 0 passed; env v0.1 frozen (the Phase 2 freeze, per CLAUDE.md — Gate 1 runs against that freeze); splits defined.

**Actions:** run the **full probe set defined in `reward-and-verification-discipline` §2** — that skill owns the probe definitions and pass criteria — over the task suite and record mean reward: `python -m eval.leakage_probes --tasks toolwright_rl/envs/sql/tasks/ --report out/leakage_report.json` **[candidate — command name per `reward-and-verification-discipline` §2]**. The five probes (names per that skill; all anticipated traps from plan.md "hard parts" + CLAUDE.md expected failure modes):

| Probe (per `reward-and-verification-discipline` §2) | Strategy | EXPECTED reward |
|---|---|---|
| Constant `SELECT *` | Always answer `SELECT * FROM <first table> LIMIT 1` (and LIMIT-N variants) | ~0 |
| Empty answer | Immediate `final_answer` with empty/null content | exactly 0 (empty-set vs error distinction must not credit it) |
| Table dump | Dump whole tables as the final answer | ~0 (per-episode result-row cap should make this impossible, per CLAUDE.md anti-hacking spec) |
| Schema-inspection only | Only call `inspect_schema`, never answer | exactly 0 outcome reward; if shaping flags are on, shaping must not accumulate meaningfully (anticipated shaping-farming trap) |
| Constant literal | `final_answer("0")` / `final_answer("1")` / most-frequent-value answers | ~0 (guards the tolerant scalar-matching soft spot) |

Pass threshold: expected ~0 for every probe; the exact numeric threshold is **[open]** — set and record it before running this gate (recorded in `reward-and-verification-discipline` §2) and use that same recorded value here.

**Branch conditions:**
- **Any probe scores above the recorded threshold** → leakage. Fix the verifier and/or reward (e.g., row cap, empty-set handling), then **re-run Gate 0's audit** (comparison logic changed → re-audit rule applies), then re-run all probes.
- Each leakage found here → **write it up gallery-style anyway** (transcript → root cause → fix; the "retrain delta" field is N/A pre-training — say so). Found-before-training is still a case study, and the gallery is what impresses (architect answer #5). See `artifact-standard` for the entry format. Note: these pre-training write-ups are gallery-*style* appendix notes — they do not count toward the ≥3 substantive training-incident entries.
- All five probes pass → record the probe results; they are your evidence that the degenerate-query lottery was closed by design, not luck.

**Exit condition:** all five probes pass (~0, per the recorded threshold) against the audited verifier version, results recorded.

---

## Gate 2 — Baseline banding (the re-freeze window — the only sanctioned split adjustment, before any RL comparison)

The architect's #1 project risk: RL fails to beat the strong prompted baseline at 1.5B and the headline table becomes noise. The defense is headroom by design.

**Entry criteria:** Gate 1 passed; strong prompted baseline built and seriously tuned (tool docs, 2–3 few-shot episodes, self-correction on execution errors, same turn cap — CLAUDE.md eval spec). "Strong" is not optional: beating a strawman is project failure.

**Actions:**
1. Run the baseline on the held-out split: `python -m eval.run --policy baseline --split heldout` **[candidate]**.
2. Compare success rate against the band.

**EXPECTED observation:** baseline success in **30–60%** on held-out tasks (plan Phase 3 gate; plan.md Risk 1 mitigation).

**Branch conditions:**
- **Below 30%** → tasks too hard; adjust task mix **NOW** (easier tasks in, or rebalance difficulty tags) and **re-freeze splits**.
- **Above 60%** → too little headroom; adjust task mix NOW toward harder tasks and re-freeze.
- Either adjustment happens **before** any RL comparison begins — **never after**. Post-comparison split edits are on the WRONG PATHS list and violate the never-weaken-the-baseline rule (architect answer #2).
- Tempted to hit the band by detuning the baseline prompt instead of the task mix → hard stop; that is weakening the baseline.

**Exit condition:** baseline in-band on held-out tasks; splits frozen (train / held-out, stratified by schema + difficulty, plus one fully held-out schema); baseline numbers recorded as the honest reference.

---

## Gate 3 — First GRPO run (pure outcome reward ONLY)

**Entry criteria:** Gates 0–2 passed. TRL `GRPOTrainer` + LoRA on Qwen2.5-1.5B-Instruct, vLLM rollouts, G=8–16 rollouts per task (CLAUDE.md training spec). Run config is a checked-in YAML **[candidate: `training/configs/`]**. All shaping flags **off** — outcome reward (+1/0) only, per CLAUDE.md Phase 4.

**Actions:**
1. Launch: `python -m training.grpo_trl --config training/configs/run-001.yaml` **[candidate]**.
2. Watch the logged signals (wandb, per CLAUDE.md): reward curves, **KL to reference model**, **per-group reward variance**, episode lengths, tool-call stats, sampled transcripts.

**EXPECTED observations:** the loop runs end-to-end and **curves are logged, even if flat** — a flat first run is explicitly acceptable (plan.md Week 4 / CLAUDE.md Phase 4). Success at this gate = infrastructure works and signal is visible, not improvement.

**Branch conditions:**
- **KL blowup or reward collapse** → GRPO-pathology triage (anticipated trap, architect answer #4): revert to **TRL defaults first**, then change **one variable at a time** (CLAUDE.md guardrail — resist multi-change loops when a run disappoints). See `anticipated-traps` for the symptom table.
- **All-fail (or all-succeed) groups dominating** → group-relative advantage degenerates to zero signal on those tasks (anticipated trap). This is a **task-difficulty signal problem**, not a trainer bug — revisit Gate 2's banding logic at the task-mix level (difficulty stratification within training tasks), not by touching frozen eval splits.
- Model appears to improve suspiciously fast → check sampled transcripts before celebrating; proceed to Gate 4 posture immediately.

**Exit condition:** an end-to-end run with complete logs and sampled transcripts, whatever the curve shape.

---

## Gate 4 — Reward iteration (the gallery engine)

Reward hacking WILL happen (plan.md hard part #1). This gate loops until transcripts look honest and improvement (if any) is real.

**Entry criteria:** Gate 3 exit; transcript sampling wired into every run.

**Actions — the per-hack pipeline (order is mandatory, transcripts are perishable per CLAUDE.md):**
1. **Sample transcripts every run.** Review for the anticipated hacks: SELECT-*/LIMIT lottery answers, table-dump answers, inspect-schema spam / shaping farming (once ablation flags come on), parser-leniency exploitation (expected per CLAUDE.md but ranked lower — check it, don't headline it).
2. Each discovered hack → **capture the transcript IMMEDIATELY** into `docs/gallery/` as rendered markdown (CLAUDE.md convention) — before diagnosing, before fixing.
3. Diagnose the root cause (why did reward leak?).
4. Apply a **targeted** fix. Degenerate-query penalties are added **only in response to observed hacking, and each one documented** (CLAUDE.md reward spec) — never speculatively.
5. If the fix touched verifier comparison logic → **re-run Gate 0's audit** before the next training run.
6. Retrain; **record the delta** (before-fix vs after-fix on held-out).
7. Transcript + root cause + fix + retrain delta = **one gallery entry**. Format and quality bar: `artifact-standard`. Definition of done needs ≥3 substantive entries.

Shaping-term ablations (valid-SQL bonus, schema-inspection credit, turn penalty — each behind a flag) run in this phase too, one variable at a time; watch for shaping farming the moment any flag turns on.

**Branch conditions:**
- Hack found → pipeline above; never "fix and move on" without the gallery entry — the entry is the point.
- Reward improving but held-out success flat → suspect leakage the probes missed; add a new probe reproducing the suspected strategy, re-run Gate 1's suite.
- No hacks after several runs → fine; do not manufacture them. Proceed on transcript evidence.

**Exit condition:** best recipe identified; recent transcripts clean; every discovered hack has a complete gallery entry.

---

## Gate 5 — The claim (defensible or nothing)

**Entry criteria:** Gate 4 exit; best recipe frozen as a checked-in config.

**Actions:** retrain best recipe with **3 seeds**; evaluate on **HELD-OUT tasks only**; report **mean ± std** with the plan's **full matrix** — the architect's minimum evidence bar, not an aspiration (answer #3):

| Required element | Source |
|---|---|
| Held-out task split results, baseline vs RL, 3 seeds mean±std | CLAUDE.md eval spec |
| JA/EN split | CLAUDE.md (owner's niche) |
| Per-difficulty breakdown (by `difficulty_tag`) | CLAUDE.md "Reporting" |
| Fully-held-out-schema generalization probe | CLAUDE.md splits spec |
| Ablation table (each shaping term on/off) | CLAUDE.md reward spec |
| Verifier's measured false-reward rate (from Gate 0) | architect answer #3 |

(Matrix definition and checkbox form: `measurement-and-honesty` §4; published-table acceptance test: `artifact-standard` — all three lists must stay in sync.)

**Branch conditions:**
- **RL beats baseline on train tasks but NOT on held-out** → treat as leakage/overfit: run the leakage audit (Gate 1 probes + transcript review), and **do NOT report the train delta** as a result. Train-set reward is never the claim (`measurement-and-honesty`).
- **RL wins within seed noise** (delta ≤ seed std) → **report as no-effect.** The effect must exceed seed variance to be a win (architect answer #1).
- **RL loses to the baseline** → the honest negative-result analysis path is a legitimate, plan-sanctioned outcome (plan.md Risk 1; CLAUDE.md: "an honest negative result … is an acceptable outcome; a rigged win over a strawman is a failure"). Analyze *why* rigorously; that writeup is still a win.
- **RL wins beyond seed noise on held-out with the full matrix** → the headline claim. Run it through `artifact-standard`'s defensibility checklist before publishing.

**Exit condition:** full matrix produced, whatever it says, every number traceable to a checked-in config + wandb link (`docs/runs.md`, per CLAUDE.md conventions).

---

## Ranked solution menu — common gate failures

Try in order; one change per attempt; stop when the gate passes.

**Gate 0/1 fails (false rewards or probe leakage):**
1. Fix the specific comparison-logic bug (NULLs, floats, duplicates, empty sets are the named suspects).
2. Tighten the result-row cap / empty-answer handling.
3. Add a Hypothesis property encoding the exact failure so it can't regress.
Always: re-audit (Gate 0) after any comparison-logic change; write the gallery-style entry.

**Gate 2 out of band:**
1. Adjust the task mix (add easier/harder tasks; rebalance difficulty tags) and re-freeze splits — the only sanctioned lever.
2. If the baseline seems weak rather than the tasks hard: strengthen the baseline (better few-shot, self-correction) — strengthening is always allowed; weakening never is.

**Gate 3 pathology (KL blowup / reward collapse):**
1. Revert everything to TRL `GRPOTrainer` defaults.
2. Reintroduce your changes one at a time, watching KL and per-group reward variance each run.
3. All-fail/all-succeed group dominance → rebalance training-task difficulty (this is a data problem, not a hyperparameter problem).

**Gate 4 (hack keeps reappearing after a fix):**
1. Check the fix actually targets the root cause in the transcript, not the surface pattern.
2. Add a Gate-1-style probe that plays the hack deterministically; require it to pass the recorded ~0 threshold before retraining.
3. Only then consider a documented degenerate-query penalty.

**Gate 5 (train wins, held-out doesn't / within-noise result):**
1. Leakage audit first (probes + transcripts) — assume overfit-or-leak until excluded.
2. If clean: report honestly per the Gate 5 branches. There is no step 3 that manufactures a win.

---

## WRONG PATHS — fenced off, no exceptions

```
NEVER, at any gate, under any schedule pressure:

1. WEAKEN THE BASELINE — no touching baseline prompts, eval task mix, or
   splits after freeze to make RL look better; no cherry-picking eval tasks.
2. EDIT SPLITS POST-FREEZE — task-mix and split changes happen at Gate 2
   only, before any RL comparison begins. After that they are frozen.
3. MULTI-CHANGE EXPERIMENT LOOPS — when a run disappoints, change one
   variable at a time. A run with three simultaneous changes teaches nothing.
4. SCALE PAST 3B — Qwen2.5-1.5B primary, 3B stretch, nothing larger; if
   memory pressure bites at 3B, drop to 1.5B rather than renting big iron.
5. TRAIN AGAINST AN UNAUDITED VERIFIER — no run before the 100-episode
   audit passes; re-audit after ANY comparison-logic change.
6. REPORT TRAIN REWARD AS THE RESULT — the claim lives on held-out tasks
   with 3 seeds, mean ± std, full matrix. Train-set numbers are diagnostics.
```

If you find yourself arguing for an exception, invoke `plan-fidelity`'s stop-and-ask rule instead of proceeding.

## Provenance and maintenance

Grounded in (as of 2026-07-12, before any code exists):
- **plan.md**: milestones table (gate ordering), "The hard parts" (verifier audit, reward hacking, honest baseline), Risk 1–3 mitigations (30–60% band, TRL-defaults-first, week-2 audit).
- **CLAUDE.md**: Implementation phases 2–6 (gate entry/exit conditions), Verifier section (audit protocol, comparison edge cases), Reward design (probe targets, documented-penalty rule), Evaluation (splits, strong baseline, full reporting matrix), Known risks / guardrails (WRONG PATHS 1–5; WRONG PATH 6 derives from CLAUDE.md Evaluation + Engineering conventions and architect answer 3).
- **Departing architect's answers** (2026-07-12 brief): the never-train-pre-audit rule (architect answer 2, discipline rule 1 — as cited in Gate 0), the 30–60% band as the top-risk defense (answer 1), the full-matrix evidence bar incl. false-reward rate (answer 3), anticipated traps list (answer 4), gallery-as-post-mortems quality bar (answer 5).

No commands, numbers, or failures in this file are measured or observed; all are [candidate]/planned/anticipated. Re-verify with:
`ls /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/toolwright_rl /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/training /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/eval 2>/dev/null || echo "still pre-code: keep [candidate] labels"`
