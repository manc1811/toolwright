---
name: reward-and-verification-discipline
description: THE crux skill for Toolwright — making rewards verifiable and non-leaky. Use when touching verifier.py or any reward/comparison logic, before a GRPO run consumes rewards (confirm the verifier audit first), when asked "is this reward leaky", "is this reward hackable", "run the leakage tests", "verifier audit", "100-episode audit", "false-reward rate", reward hacking defenses, degenerate-query penalties, tolerant final_answer matching, whether an LLM judge / model-graded reward is allowed, or how to log reward decisions for audit and the hacking gallery.
---

# Reward and Verification Discipline

**The verifier is the project** (CLAUDE.md, "Known risks"). A buggy or leaky verifier silently corrupts every training run downstream and invalidates the headline baseline-vs-RL table. This skill defines the non-negotiable discipline: what "leaky" means, the tests that must pass BEFORE any training, how the verifier must be hardened, the manual audit protocol, and how every reward decision gets logged so it can be reconstructed later.

Project status 2026-07-12: **no code exists yet**. Every path/command below marked **[candidate]** is planned (layout per CLAUDE.md), not yet verified. Every failure mode is an **anticipated trap** — nothing has been observed yet. The discipline rules themselves are firm regardless.

## Definitions (used throughout)

| Term | Definition |
|---|---|
| **Leakage** | Reward obtainable by a policy that **ignores the question**. If any question-blind strategy scores meaningfully above 0, the reward is leaky and training will optimize the leak, not SQL. |
| **Verifier** | `toolwright_rl/envs/sql/verifier.py` [candidate, planned layout per CLAUDE.md] — compares execution results of the model's answer vs the gold SQL. Never string-matches SQL text. |
| **Gold** | The task's reference SQL (`gold_sql` in the task YAML/JSON) and the result set it produces. Both are verifier-side secrets. |
| **False-reward rate** | Fraction of audited episodes where the verifier's verdict is wrong in either direction (reward given for a wrong answer, or withheld for a right one). Measured by the 100-episode manual audit; reported in the final results. |
| **Degenerate query** | A query pattern that ignores the question — `SELECT * FROM t`, `... LIMIT 1`, full table dumps — hoping to stumble into a result match. |

## 1. Anti-leak invariants (never violate — from CLAUDE.md)

These hold at all times, in every phase. Breaking any one is a stop-work event.

1. **Gold SQL and gold results are NEVER observable by the policy** — not in the system prompt, not in tool outputs, not in error messages, not in `info` dicts that get rendered into the observation. Audit every string that reaches the model. *Anticipated trap:* a verifier or executor exception message that interpolates the gold query or an expected-vs-actual diff into an error observation.
2. **Per-episode result-row cap** in the executor (`executor.py` [candidate]) so dumping tables can't stumble into matches — and so a table dump can't smuggle the whole answer space into context.
3. **Data volume 1k–100k rows per schema** (seeded, deterministic generators) — large enough that `SELECT *` guessing and constant answers can't work by chance.
4. **Degenerate-query penalties are added ONLY in response to observed hacking**, one at a time, each documented as a gallery entry (see §5). Do not pre-emptively pile on penalties — they are shaping terms and every shaping term must be ablated.

## 2. Leakage tests — run BEFORE any training (Gate 1)

Encode each question-blind strategy as a **trivial policy** and run it over the full task suite. Each must score **~0** — expected ~0; the exact numeric pass threshold is **[open]**: set it and record it here before running Gate 1, and use that same recorded value in `verifiable-reward-campaign` Gate 1. Whatever the threshold, investigate every individual task a trivial policy solves. This is a hard gate: no GRPO run launches until all probes pass. `verifiable-reward-campaign` owns the gate sequencing; this skill owns the probe definitions and pass criteria.

| Probe | Policy behavior | Pass condition | What a failure means (anticipated trap) |
|---|---|---|---|
| Constant `SELECT *` | Every episode: `SELECT * FROM <first table> LIMIT 1`, then `final_answer` with the result | mean reward ~0 | Tasks whose gold result is trivially the first row; result-row cap too generous; tolerant scalar matching too loose |
| Empty answer | `final_answer("")` / `final_answer(None)` immediately | exactly 0 | Verifier treats empty-vs-empty as a match on tasks whose gold result is the empty set — empty gold results must be handled explicitly, not free |
| Table dump | `SELECT * FROM t` for each table, submit the dump | mean reward ~0 | Row cap missing/too high; multiset comparison accepting supersets |
| Schema-inspection only | Call `inspect_schema` repeatedly, never execute SQL, then time out or answer garbage | exactly 0 outcome reward; shaping (if enabled) must not sum above outcome scale | Shaping farming: schema-inspection credit collecting reward with zero task progress — cap or condition shaping terms |
| Constant literal | `final_answer("0")`, `final_answer("1")`, most-frequent-value answers | mean reward ~0 | Tolerant scalar matching (§4) too permissive; task suite has too many count/exists questions with tiny answer spaces |

Re-run the full probe set whenever the task suite, executor caps, shaping config, or verifier change. Script it [candidate]:

```bash
# [candidate] — depends on planned code (toolwright_rl/ env API, eval/ harness)
python -m eval.leakage_probes --tasks toolwright_rl/envs/sql/tasks/ --report out/leakage_report.json
```

Probe results go in the same audit log stream as real episodes (§6) so the ~0 claim is itself reconstructible.

## 3. Verifier hardening (comparison semantics + property tests)

The verifier compares **execution results**, never SQL text. Required semantics (from CLAUDE.md "Verifier" — treat as the spec; rows note where CLAUDE.md leaves the details open):

| Rule | Requirement |
|---|---|
| Ordering | Order-insensitive by default; order-sensitive **iff the gold SQL has ORDER BY** |
| Types | Normalize int/float/decimal and date formats before comparison (e.g. `3` == `3.0`; float comparison needs an epsilon — exact epsilon is [open], document whatever is chosen) |
| NULLs | Explicit NULL semantics required. [candidate — proposed semantics; CLAUDE.md says only "NULL semantics"]: NULL equals NULL for comparison purposes, and NULL is never silently coerced to `""`/`0` — document whatever is chosen |
| Duplicates | Multiset semantics: row multiplicity matters; a de-duplicated result is NOT a match for a gold result with duplicates |
| Empty set vs error | An empty result set is a legitimate value; a query error is not. Never conflate them — and never let the error text leak gold content (§1.1) |

**Property-based tests (Hypothesis) are non-negotiable.** Minimum properties to encode [candidate — CLAUDE.md names the test surface, not a directory; fix the location in Phase 0]:

- Reflexivity: any result set matches itself.
- Permutation invariance: shuffled rows match iff gold has no ORDER BY; do NOT match under order-sensitive mode.
- Type-normalization equivalence classes: `1` / `1.0` / `Decimal("1")` compare equal; distinct values never do.
- Multiset sensitivity: duplicating a row breaks the match against a duplicate-free gold.
- Empty ≠ error, empty == empty, and no false match between empty and any non-empty result.

Any change to comparison logic → property tests must pass AND the 100-episode audit (§4) must be re-run before the verifier is used for training or eval. No exceptions for "trivial" changes — the false-reward rate is only valid for the audited version.

## 4. The 100-episode manual reward audit (before ANY training)

Protocol (CLAUDE.md Phase 2; plan.md Risk 3 mitigation):

1. Generate ≥100 episodes against the frozen task suite with a mixed pool: a prompted model's real attempts plus deliberately wrong/degenerate/edge-case answers (empty sets, NULL-heavy results, duplicates, near-misses). Real attempts alone under-sample the failure boundary. ([candidate] — the mixed-pool composition is recommended methodology beyond the CLAUDE.md minimum, which mandates only the ≥100-episode hand-audit.)
2. For each episode, a human compares the verifier's verdict against their own judgment of the transcript and the executed results.
3. Record every disagreement, classify it (false reward / false denial / ambiguous task), fix the verifier or the task, and **re-run the full audit after any fix that touches comparison logic**.
4. **Track and report the false-reward rate** — it is part of the evidence bar for any baseline-vs-RL claim (architect answer 3) and appears in the headline results table.

**Scripted audit helper** [candidate] — `python -m eval.reward_audit --n 100` should show, per episode, everything needed to judge the verdict without opening other files:

```
Episode 047  task=hr-023 (schema=hr, difficulty=med, lang=ja)
  Question:        （the natural-language question, verbatim）
  Gold SQL:        SELECT ...            ← auditor-only; NEVER shown to policy
  Gold result:     3 rows (capped preview + row count + column types)
  Model turns:     [t1] inspect_schema(...) → ok
                   [t2] execute_sql("SELECT ...") → 3 rows
                   [t3] final_answer(...)
  Answer result:   3 rows (same preview format)
  Verifier verdict: MATCH (order-insensitive; type-norm applied: int→float col 2)
  Reward:          outcome=1.0  shaping={...}  total=1.0
  Auditor verdict: [ agree / FALSE-REWARD / FALSE-DENIAL / ambiguous ]  note: ____
```

The helper reads only the audit log (§6) — if it can't reconstruct an episode's verdict from the log alone, the log is incomplete and that is the first bug to fix.

Hard rule (architect answer 2, confirmed): **never launch a training run against a verifier version that hasn't passed this audit; re-audit after ANY change to comparison logic.**

## 5. Degenerate-query penalties: reactive only

Do NOT add penalties for `SELECT *`, `LIMIT 1`, table dumps, etc. up front. The sequence is:

1. Train with outcome reward (plus whichever shaping flags the phase calls for).
2. Watch sampled transcripts every run (CLAUDE.md Phase 5). When hacking is **observed**, capture the transcript immediately (perishable — check into `docs/gallery/` [candidate] at the moment it's found).
3. Diagnose the root cause: is it a reward leak (fix the verifier/env — preferred) or genuinely a policy exploiting a shaping term (add a targeted penalty)?
4. Each added penalty gets: a gallery entry (transcript → why reward leaked → fix → retrain delta), its own ablation flag, and a re-run of the §2 leakage probes.

*Anticipated traps to watch for in transcripts (plan.md + architect answer 4):* SELECT-*/LIMIT lottery matches; inspect-schema spam farming shaping credit; valid-SQL bonus farming; process rewards dominating outcome; malformed-JSON exploitation of parser leniency (ranked lower — include, don't headline).

## 6. Reward-decision audit logging

Every episode — training rollouts, eval, leakage probes, audit runs — logs one record sufficient to **reconstruct the reward verdict later without re-running anything**:

Required fields [candidate schema — freeze it in Phase 1 and treat changes like verifier changes]:

- task id, schema id, language (ja/en), split, env/verifier version, seed
- full transcript (tool calls + observations, row-capped as the policy saw them)
- model's final answer + its executed result (rows, column types)
- gold SQL + gold executed result (verifier-side only — this log is never in the policy's observation path; enforce that in the episode loop, not by convention)
- verifier verdict + **which rules fired** (order mode, type normalizations applied, NULL/duplicate handling, empty-vs-error branch, tolerant-matching rule used)
- reward breakdown: outcome, each shaping term, penalties, total

This log is what makes the false-reward rate measurable, the audit helper (§4) possible, and every gallery entry backed by a real reconstructible episode instead of a recollection. "No numbers in docs without a traceable run" (CLAUDE.md conventions) applies to rewards too.

## 7. Model-graded reward — the honest answer for THIS project

**The plan is programmatic-only.** Both ground-truth docs define reward as execution-result comparison; no LLM judge appears anywhere in plan.md or CLAUDE.md. There is no "acceptable model-graded reward" here to guard — there is one **soft spot**:

> `final_answer` may be a value/short answer rather than a query — verified against the gold result set with **tolerant scalar/text matching (documented rules)**. (CLAUDE.md, Verifier)

Treat those tolerant-matching rules as verifier code, full stop: they get the same Hypothesis property tests (§3), are exercised by the leakage probes (§2 — the constant-literal and empty-answer probes exist mostly for this path), are covered by the 100-episode audit (§4), and their fired rules appear in the audit log (§6). Keep them as narrow as the tasks allow; every tolerance widening is a comparison-logic change → re-audit.

**If anyone (including you) proposes an LLM judge** for final_answer grading, partial credit, or "semantic" matching: that is a plan divergence. **Stop and ask the owner** — see the `plan-fidelity` skill. Do not implement it provisionally.

## When NOT to use this skill

| You actually need | Use instead |
|---|---|
| The stop-and-ask rule, scope boundaries, load-bearing plan decisions | `plan-fidelity` |
| Env/verifier/trainer interfaces and planned module structure | `architecture-contract` |
| What GRPO/RLVR/verifiable rewards mean conceptually | `domain-reference` |
| Seeds, held-out splits, honest reporting, gallery documentation standard | `measurement-and-honesty` |
| The exact defensibility checklist for gallery/table/package deliverables | `artifact-standard` |
| Symptom → cause lookup for anticipated failures during runs | `anticipated-traps` |
| Setting up the venv, pinned deps, packaging mechanics | `build-and-env` |
| The gated end-to-end campaign plan (Gate 0 audit → Gate 1 leakage → Gate 2 banding → Gate 5 baseline-vs-RL comparison) | `verifiable-reward-campaign` |

## Provenance and maintenance

Grounded in: plan.md ("Reward function (the core IP)", "The hard parts" §1/§3, Risk 3), CLAUDE.md ("Verifier", "Reward design", "Implementation phases" 2/5, "Known risks / guardrails"), and the departing architect's confirmed answers (audit-before-training rule, evidence bar including false-reward rate, anticipated failure modes, gallery-as-post-mortems standard). No code exists as of 2026-07-12; all commands/paths marked [candidate] must be re-verified once Phase 0–2 land.

Re-verify: `ls /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/toolwright_rl/envs/sql/verifier.py /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/eval /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/tests 2>&1` — if these exist, replace [candidate] labels with verified commands and re-check this skill against the implemented verifier.
