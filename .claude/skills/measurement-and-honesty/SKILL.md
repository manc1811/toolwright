---
name: measurement-and-honesty
description: How to report Toolwright results without lying. Use when asking "can I report this number", "is this measurement valid", reporting success rates, building the baseline-vs-RL table, deciding what counts as a "win", setting up train/held-out splits, freezing the eval suite, running the 3-seed sweep, computing mean±std, recording a run in docs/runs.md, linking wandb runs, making gallery numbers traceable, or when tempted to quote a training reward curve as a result.
---

# Measurement and Honesty

Honest reporting rules for Toolwright (text-to-SQL RL environment + GRPO pipeline). The project's stated failure condition is not "RL loses" — it is "a rigged win over a strawman" (CLAUDE.md, "What this project is"). An honest negative result is an acceptable outcome. Everything below exists to keep every reported number defensible under hostile questioning.

**Project state (2026-07-12):** no code exists yet — only plan.md and CLAUDE.md. All paths below are the planned layout per CLAUDE.md; commands touching them are **[candidate]** until the files exist. The one exception is `scripts/seed_stats.py` in this skill, which runs today.

## When NOT to use this skill

| You are actually doing… | Use instead |
|---|---|
| Designing/fixing the reward or verifier, leakage detection, reward audit | `reward-and-verification-discipline` |
| Final defensibility checklist for the shipped gallery / table / package, worked examples | `artifact-standard` |
| Running the gated experiment plan end-to-end (Gate 0 verifier audit → Gate 1 leakage → Gate 2 baseline banding → Gate 5 baseline-vs-RL claim) | `verifiable-reward-campaign` |
| Checking whether a change violates scope or a load-bearing plan decision | `plan-fidelity` |
| Env API / trainer / rollout structure questions | `architecture-contract` |
| GRPO/RLVR concepts (what is group-relative advantage, etc.) | `domain-reference` |
| Symptom → likely-cause triage of a live failure (KL blowup, reward collapse, …) | `anticipated-traps` |
| Setting up the venv, pinning deps, packaging mechanics | `build-and-env` |

This skill owns: seeds/determinism for *reporting*, split discipline, the train-reward iron rule, the evidence matrix, baseline strength as a *measurement* requirement, run traceability, and the measurement rules for gallery numbers (the entry *format* is owned by `artifact-standard`).

## 1. Determinism and pinning (precondition for any number)

A number you cannot regenerate is not a result. Per CLAUDE.md ("Engineering conventions" + architect rule 3: "Determinism is sacred"):

- **Seeded everything:** schema data generators, eval-time sampling, episode loop. No unseeded randomness, no time-dependent behavior anywhere in env or eval.
- **Pinned model revisions:** load the policy/base model by exact revision (e.g. HF `revision=` commit hash), never a floating tag. Record the revision in the run config.
- **Pinned deps:** no unpinned dependencies in env or training stacks (exact pinning mechanics: see `build-and-env`).
- Env spec: sandboxed read-only SQLite executor, deterministic seeded data, per-query timeout/row caps — determinism is an env contract, not an eval afterthought.

Before quoting any eval number, confirm: same env version, same task-suite freeze, same model revision, same eval seed → same number. **[candidate]** check once code exists: run the eval twice back-to-back and diff the per-task outcomes.

## 2. Split discipline

Per CLAUDE.md "Evaluation":

1. **Train / held-out task split**, stratified by **schema + difficulty** (`difficulty_tag` is a field on every task per the planned task format).
2. **One fully held-out schema** — never seen in training in any form — as the generalization probe.
3. Splits are **FROZEN before the RL comparison** and never edited after. The only sanctioned adjustment window is Phase 3's baseline-difficulty gate (Section 5), which adjusts the *task mix* and then **re-freezes**. After that: no adding, removing, or re-bucketing tasks, ever. If a frozen task turns out to be broken (bad gold SQL), that is a plan-uncovered event — **stop and ask the owner per `plan-fidelity` before publishing either variant**; the honest default (proposed convention, not in plan.md/CLAUDE.md) is to document it and report results with and without it — never silently drop it.
4. No cherry-picking eval tasks (architect rule 2). Every held-out task is in every reported eval.

**[candidate]** freeze mechanics once code exists: split membership committed as a file (e.g. task-ID lists) at freeze time, referenced by hash in run configs — never recomputed at eval time.

## 3. The iron rule: train-set reward is NEVER a success number

- **Training reward curves are diagnostics.** They tell you the run is alive (or KL blew up, or reward collapsed). They appear in the writeup only as *training curves*, clearly labeled.
- **The only numbers ever called "success rate" come from held-out eval** with the verifier's outcome reward (+1 correct final answer, 0 otherwise). Shaped/process reward is never a success metric anywhere — it is a training signal.
- Reward hacking makes train reward specifically untrustworthy: the expected failure modes (SELECT-* lottery, shaping farming) inflate train reward while held-out success stays flat. Quoting train reward is quoting the hack.
- If someone (including you) writes "the model reached X% during training" in any doc, that is a violation. Rewrite as a held-out number or delete it.

## 4. The evidence matrix — blocking checklist for any baseline-vs-RL claim

The architect set this as the **minimum bar, not an aspiration** (architect answer 3 = plan.md "Proof artifacts" + CLAUDE.md "Reporting"). Do not publish, blog, or claim a comparison result until ALL boxes check:

- [ ] **Held-out tasks only** — every number from the frozen held-out split (Section 2).
- [ ] **3 training seeds, mean ± std** — the RL side is 3 independent training runs; report mean ± sample std. The effect must exceed seed variance (architect answer 1): if |RL mean − baseline| is within the seed std band, report "no significant difference", not a win.
- [ ] **JA/EN split** — success rates broken out for Japanese vs English questions.
- [ ] **Per-difficulty breakdown** — success rates broken out by `difficulty_tag` (CLAUDE.md "Reporting"; matches `artifact-standard`'s table requirements).
- [ ] **Held-out-schema probe** — success on the fully unseen schema, reported separately.
- [ ] **Ablation table** — each process-shaping term (valid-SQL bonus, schema-inspection credit, turn penalty) on/off.
- [ ] **Verifier false-reward rate** — the measured rate from the ≥100-episode manual audit (owned by `reward-and-verification-discipline`; this skill requires the *number* to be printed next to the table, because every success rate has that error bar baked in).

Any box unchecked → the claim is "preliminary, single-seed/partial — not defensible" and must be labeled so wherever it appears.

Helper (runs today, stdlib-only — tested 2026-07-12):

```bash
python3 .claude/skills/measurement-and-honesty/scripts/seed_stats.py \
  --label "GRPO best recipe (held-out)" 41/120 38/120 44/120
# → | GRPO best recipe (held-out) | 34.2% ± 2.5% | 41/120, 38/120, 44/120 | 3 |
```

It refuses mixed eval-set sizes (seeds must share one frozen held-out set) and flags single-seed rows as below the reporting bar.

## 5. The strong-baseline requirement

The comparison target is a **strong prompted baseline**: the same base model with best-effort prompting — tool docs, 2–3 few-shot episodes, self-correction retries on execution errors, **same turn cap** (default 8) as the RL policy. Tune it seriously *before* any RL comparison (CLAUDE.md "Prompted baseline").

- **The 30–60% band gate (Phase 3):** the baseline must land at 30–60% success on the held-out split. Outside the band → adjust the *task mix* (not the baseline) NOW, then re-freeze the suite. This is the designed headroom against the project's biggest risk: RL failing to beat the baseline at 1.5B (architect answer 1).
- **Immutable after freeze** (architect rule 2): after the Phase 3 freeze, baseline prompts, few-shot examples, retry logic, eval task mix, and splits are all immutable — no changes in *either* direction, including "improvements". Strengthening the baseline is sanctioned only in the pre-freeze window (Phase 3 tuning / `verifiable-reward-campaign` Gate 2). If the baseline or eval mix must change post-freeze for any reason, that is a **new freeze**: re-run BOTH arms (baseline and RL) against the re-frozen setup before any RL comparison is claimed — and never make such a change in response to RL results. Degrading the baseline in any way is project failure (WRONG PATH #1 in `verifiable-reward-campaign`).
- If RL still loses: write the honest negative-result analysis. That outcome is explicitly acceptable per plan.md Risk 1 and CLAUDE.md.

## 6. Reproducible training runs

Per CLAUDE.md "Engineering conventions" and `training/configs/` (planned layout):

- **Every run = a checked-in YAML config.** No untracked experiments. **[candidate]** location: `training/configs/`.
- **Every run gets a wandb link recorded in `docs/runs.md`** **[candidate]** — one line per run: config path, wandb URL, seed, model revision, env/task-suite version, one-sentence purpose.
- **No number in any doc without a traceable run.** Every figure in README, blog, devlog, or gallery must trace to a `docs/runs.md` entry → wandb run → committed config. If you cannot produce that chain, the number comes out of the doc.
- One variable at a time between runs (CLAUDE.md guardrail) — otherwise the runs.md history cannot explain what changed a result.

## 7. Gallery documentation standard — incident post-mortems

The reward-hacking gallery is the most senior artifact in the project (plan.md "The hard parts"; architect answer 5: depth of judgment over breadth). Write entries like incident post-mortems, not bug notes.

**Capture transcripts THE MOMENT hacking appears.** CLAUDE.md is explicit: they are perishable and easy to lose — the next reward fix or retrain destroys the reproduction. Rendered-markdown transcripts go into `docs/gallery/` **[candidate]** at the moment of discovery (transcript renderer: `toolwright_rl/render/`, planned layout per CLAUDE.md).

**Entry structure and the acceptance checklist are owned by `artifact-standard`** (six required sections — reproducibility header, transcript, symptom, root cause, fix, retrain delta — plus the per-entry checklist). Write entries to that spec; do not invent a shorter format. This skill adds the measurement rules that every entry must obey: capture immediately (above), retrain deltas are held-out numbers from traceable runs both sides (never train-reward before/after), and an honest "mitigated but not eliminated / not yet fixed" caveat beats a vague claim.

Anticipated hack classes to watch for (none observed yet — no training has run): degenerate-query lottery (SELECT-*/LIMIT stumbling into matches, table dumps), shaping farming (inspect-schema spam, valid-SQL bonus farming, process reward dominating outcome), GRPO pathologies (KL blowup, reward collapse, degenerate group-relative advantage when a group uniformly fails/succeeds), and parser-leniency exploitation (expected per CLAUDE.md, ranked lower by the owner). Diagnosis playbook: `anticipated-traps`. Definition of done: ≥3 substantive entries (CLAUDE.md).

## Scripts

| Script | Status | What it does |
|---|---|---|
| `scripts/seed_stats.py` | **Tested 2026-07-12** (Python 3 stdlib only) | Per-seed `successes/total` counts → mean±std markdown table row; rejects mismatched eval-set sizes; labels single-seed rows as below the bar |

No other scripts ship yet: anything else (split freezer, runs.md checker, eval-determinism diff) depends on planned code and would be untestable today — add them as the code lands, with a `# [candidate]` header if they must precede it.

## Provenance and maintenance

Grounded in: plan.md ("Architecture" eval line, "The hard parts" #3–4, "Proof artifacts", "Budget & risks" Risk 1); CLAUDE.md ("Evaluation", "Reward design", "Engineering conventions", "Implementation phases" 3/5/6, "Definition of done", "Known risks / guardrails"); departing architect answers 1–5 (baseline gate + seed-variance bar, never-weaken/no-cherry-pick, determinism, full evidence matrix as minimum bar, gallery-as-post-mortems). No code existed at authoring time (2026-07-12); all in-repo paths are planned layout.

Re-verify: `grep -n "Evaluation\|Reporting\|runs.md\|gallery\|30–60\|3 seeds\|false-reward" /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/CLAUDE.md` and re-read plan.md "Proof artifacts" — update this skill if splits, seed count, band, or matrix items changed.
