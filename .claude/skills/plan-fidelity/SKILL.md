---
name: plan-fidelity
description: Load-bearing plan decisions, invariants, hard scope boundaries, and the stop-and-ask rule for the Toolwright project. Use when tempted to diverge from plan.md, when deciding "should I add/skip/change X", "is this in scope", "can I use a bigger model", "can I skip the verifier audit", "can I add a second domain", "should I adjust the baseline", "can I switch off GRPO", or before starting any new phase of work.
---

# plan-fidelity — the invariants of Toolwright, and when to STOP AND ASK

**Status as of 2026-07-12: NO code exists.** Only `plan.md` and `CLAUDE.md` exist in the repo. Every in-repo path below is the planned layout per CLAUDE.md, not a file you can open. Every command below that touches project code is **[candidate]**.

## What this skill is

Toolwright is (1) a pip-installable Gym-style multi-turn text-to-SQL tool-use environment over SQLite with programmatically verifiable rewards, and (2) a GRPO (Group Relative Policy Optimization) / RLVR (RL with Verifiable Rewards) training pipeline — TRL `GRPOTrainer` + LoRA (low-rank adapters), Qwen2.5-1.5B primary, vLLM rollouts; concepts explained in `domain-reference` — evaluated against a STRONG prompted baseline. This skill lists the decisions in `plan.md` and `CLAUDE.md` that are **load-bearing** — the project's value collapses if they break — and the rule that governs every one of them:

> **THE RULE: If you are about to do anything this skill forbids, or anything the plan does not cover, you do not improvise. You STOP, state (a) what you want to do, (b) which plan invariant it touches, (c) why, and you ASK the owner (Mansi). Silently diverging from the plan — even to "improve" it — is the one failure mode this skill exists to prevent.**

A "wrong" answer from the owner costs one round-trip. A silent divergence can cost the whole headline artifact (e.g., a rigged baseline invalidates the baseline-vs-RL table; an unaudited verifier silently corrupts all training downstream).

## Hard scope boundaries (do not violate — CLAUDE.md "Hard scope boundaries")

| Boundary | The line | Never |
|---|---|---|
| Model size | Qwen2.5-1.5B-Instruct primary; 3B stretch. LoRA + bf16 (bfloat16 precision), must fit a 24GB GPU (short cloud A100 bursts OK, same code) | Nothing larger than 3B. No full-parameter training. If memory pressure bites at 3B, drop to 1.5B — do not rent big iron |
| Domain | ONE domain done deeply: text-to-SQL over SQLite | No file-ops/MCP second domain until the SQL domain is fully done (trained, ablated, written up — i.e., Phase 6 complete) |
| Algorithm | GRPO via TRL `GRPOTrainer` + a small from-scratch GRPO reimplementation (educational appendix, validated vs TRL on a toy task) | No PPO/critic training runs. No other RL algorithms |
| Agent type | Tool-calling over SQLite (`execute_sql`, `inspect_schema`, `final_answer`) | No web agents, no browsing, no massive task suites, no multi-node training |
| Task suite | ~300–500 tasks over 5–10 schemas, EN + JA (band from CLAUDE.md "Architecture") | No suite inflation beyond this band without asking (derived from the "no massive task suites" boundary) |

## Phase ordering and gates (CLAUDE.md "Implementation phases" — ordered, no dates)

Phases are **strictly ordered**. Each phase ends with tests green plus a `docs/devlog/NN-*.md` entry (planned layout per CLAUDE.md). Do not start phase N+1 with phase N's gate unmet.

| Phase | Deliverable | Gate to pass before moving on |
|---|---|---|
| 0 Scaffold | Package layout, ruff+pytest+CI (CPU-only env tests), pinned deps, wandb wiring | Tests green |
| 1 Environment core | 2 schemas + seeded data gens, executor sandbox, episode loop + strict parser, Gym API, ~50 seed tasks, transcript renderer | Unit tests for parser edge cases + executor guards |
| 2 Verifier + task suite | Full comparison logic + Hypothesis property tests; 5–10 schemas / 300+ tasks (EN+JA) | **≥100-episode manual reward audit passed; everything found is fixed; env frozen at v0.1. NO TRAINING BEFORE THIS AUDIT** |
| 3 Strong prompted baseline | Few-shot + self-correction baseline, tuned seriously; honest numbers on held-out split | **Baseline success on held-out tasks must land in the 30–60% band. If outside, adjust the task mix NOW and re-freeze — do not proceed to training with a too-easy or too-hard suite** |
| 4 GRPO end-to-end | vLLM rollouts + TRL GRPOTrainer + LoRA on 1.5B; **pure outcome reward only**; curves logged even if flat | Loop runs end-to-end. From here: one variable at a time |
| 5 Reward iteration | Catch hacking from sampled transcripts; fix reward/verifier; retrain; write gallery entries **as they happen**; ablate shaping terms | Real improvement over baseline, or a characterization of why not |
| 6 Rigor pass | Best recipe × 3 seeds; full eval matrix (JA/EN, difficulty, held-out schema); from-scratch GRPO appendix validated | Full matrix reported |
| 7 (Optional) MCP file-ops domain | — | **Only if Phase 6 is fully complete** |
| 8 Deliverables | README-as-paper, PyPI package, blog draft | Definition of done in CLAUDE.md |

**The two gates most likely to be rationalized away:**

1. **Phase 3 baseline band (30–60%).** This is the project's #1 risk defense. The hardest bet is that RL may fail to beat a strong prompted baseline at 1.5B; the band creates headroom by design (it does not guarantee RL can realize it — the honest-negative path exists for exactly that case). A baseline at 85% leaves no room for RL to show a win; a baseline at 5% makes any win look inflated. Adjust the task mix BEFORE freezing the suite, never after.
2. **Phase 2 verifier audit ("no training before verifier audit").** A buggy verifier silently corrupts all training downstream, and the corruption is invisible in curves. Hand-audit ≥100 episodes' reward assignments before ANY training run; re-audit after ANY change to comparison logic; track and report the false-reward rate.

## The four never-break discipline rules (architect-confirmed)

These outrank everything, including deadlines and "just this once":

1. **Never launch a training run against a verifier version that has not passed the 100-episode manual reward audit.** Re-audit after ANY change to comparison logic — even a "trivial" NULL-handling or float-tolerance tweak.
2. **Never weaken the baseline.** After freeze: no touching baseline prompts, eval task mix, or splits to make RL look better; no cherry-picking eval tasks. If RL loses, analyze why — that writeup is still a win.
3. **Determinism is sacred.** No unseeded randomness, no unpinned deps, no time-dependent behavior anywhere in env or eval. Seeded data generation, seeded eval sampling, pinned model revisions.
4. **No scope creep.** No file-ops domain, nothing above 3B, no extra features before the SQL domain + rigor pass (3 seeds, full eval matrix) are complete.

## Design decisions that look optional but are load-bearing

Each of these will tempt you as "an easy simplification." Each is deliberate. Do not undo any of them without asking.

| Decision | Looks like | Actually is |
|---|---|---|
| `reset` gives schema **names only**, not full DDL | An inconvenience you could "fix" by including column info in the prompt | An explicit design decision (CLAUDE.md episode protocol) forcing `inspect_schema` use — it is what makes multi-turn behavior *necessary*, which is the whole point of a multi-turn RL environment |
| Gold SQL and gold results are NEVER observable by the policy | Over-caution — surely error messages can quote the expected result? | The core anti-leakage invariant. No leak into prompts, error messages, or tool outputs, ever. One leak turns "learned SQL" into "learned to copy" |
| Zero-torch env core (`toolwright_rl/` has no heavyweight deps; training extras in `[train]`) | Packaging pedantry | What makes `pip install toolwright-rl` a standalone OSS artifact a stranger can use — one of the five proof artifacts. Adding torch to the env core kills it |
| Every training run is a checked-in YAML config (`training/configs/`, planned layout per CLAUDE.md) + wandb link in `docs/runs.md` | Bureaucracy slowing iteration | "No untracked experiments" / "no numbers in docs without a traceable run" — the reproducibility spine of every reported number |
| Honest negative result is an acceptable outcome | A consolation prize to be avoided at all costs | An explicitly sanctioned ending (plan.md Risk 1, CLAUDE.md). A rigged win over a strawman is *project failure*; a rigorous negative analysis is publishable and senior. This removes every incentive to cheat the comparison |
| Degenerate-query penalties added ONLY in response to observed hacking, each documented | Something to preemptively hard-code | The reward-hacking gallery's raw material. Preemptive penalties destroy the catch → diagnose → fix → retrain-delta case studies, the most senior artifact in the project |
| Phase 4 starts with pure outcome reward only | Slow — why not turn shaping on from day 1? | Establishes the unshaped reference; every shaping term must be ablated on/off, which requires the pure-outcome run |
| Data volume 1k–100k rows per schema, per-episode result-row cap | Arbitrary numbers | Sized so SELECT-* guessing and table dumps can't stumble into result matches (the degenerate-query lottery) |

## When you are tempted to diverge

| Temptation | Why the plan forbids it | What to do instead |
|---|---|---|
| "The verifier change was tiny — skip the re-audit and start training" | Discipline rule 1. A buggy verifier silently corrupts all downstream training; the false-reward rate is a reported deliverable | STOP AND ASK. Default action: run the ≥100-episode audit again first |
| "Baseline is at 70% — let's just proceed, RL might still beat it" (or: quietly make eval tasks harder after freeze) | Phase 3 gate + discipline rule 2. Outside the 30–60% band the headline table is noise; post-freeze split edits are baseline-rigging | STOP AND ASK. The sanctioned path is: adjust task mix *before* freeze, re-freeze, re-measure baseline |
| "The baseline prompt is *too* good — tone it down so RL wins" | Discipline rule 2, verbatim: a rigged win over a strawman is project failure | Never. Report the honest number. If RL loses, write the negative-result analysis — that is an accepted deliverable |
| "3B is struggling on 24GB — rent an 8×A100 and try 7B" | Hard scope boundary: nothing above 3B; drop to 1.5B under memory pressure rather than renting big iron | STOP AND ASK if you believe scale is the blocker. Default: fall back to 1.5B |
| "SQL is basically working — start the file-ops/MCP domain in parallel" | Discipline rule 4 + Phase 7 precondition: second domain only after Phase 6 (3 seeds + full eval matrix) is fully complete | STOP AND ASK. Default: deepen SQL analysis instead (plan.md week 7 explicitly offers this) |
| "Include the schema DDL (or gold-result shape) in the prompt to speed convergence" | Kills the schema-names-only design that forces multi-turn behavior; gold-anything in observations is the leakage invariant | STOP AND ASK before touching the episode protocol |
| "Quote the expected result in the SQL error message to help the model self-correct" | Gold SQL/results must never be observable — including error messages and tool outputs | Never. Error observations may describe the model's own failure only |
| "This run disappointed — change reward, LR, and group size together and rerun" | CLAUDE.md guardrail: one variable at a time; multi-change loops make results unattributable | Change ONE variable, rerun, log. If stuck, ask before batching changes |
| "Quick exploratory run, no config file" | Every run is a checked-in YAML; no untracked experiments, no numbers without a traceable run | Write the YAML first. It costs a minute |
| "Add a preemptive penalty for SELECT-* before any hacking is observed" | Degenerate-query penalties are added ONLY in response to observed hacking, each documented — that observation IS the gallery | Wait for the hack, capture the transcript immediately, then fix and document |
| "PPO/DAPO/some newer algorithm would probably work better here" | Hard scope boundary: GRPO-only (TRL GRPOTrainer + from-scratch appendix). No PPO/critic runs | STOP AND ASK with your reasoning. Do not start the run |
| "Skip the from-scratch GRPO appendix, TRL works" | It is in the definition of done and the core "builds the trainer, not just calls it" evidence | STOP AND ASK before cutting any definition-of-done item |
| "Report the 1-seed result now, add seeds later" | Evidence bar for any defensible baseline-vs-RL claim is the FULL matrix: held-out split, 3 seeds mean±std, JA/EN split, held-out-schema probe, ablation table, measured false-reward rate | Present partial numbers only as explicitly provisional; the claim ships only with the full matrix (see `measurement-and-honesty`) |
| "Write the gallery entries at the end, from memory" | Gallery entries are perishable; CLAUDE.md: capture transcripts the moment they appear, check into `docs/gallery/` immediately | Capture now. The gallery is the most senior artifact in the project |
| "Use dict-ordering / wall-clock / unseeded sampling, it's just eval" | Discipline rule 3: determinism everywhere, including eval | Seed it, pin it. No exceptions |

If your temptation is not in this table and the plan does not cover it: that is itself the trigger. STOP AND ASK.

## When NOT to use this skill

- **How the env/verifier/trainer is structured and why** (interfaces, module layout) → `architecture-contract`
- **What GRPO/verifiable rewards/tool-use envs even are** → `domain-reference`
- **Designing or auditing the reward and verifier** (leakage tests, audit protocol) → `reward-and-verification-discipline`
- **How to report results honestly** (seeds, splits, run docs, gallery standard) → `measurement-and-honesty`
- **The exact defensibility checklist for the gallery / table / package** → `artifact-standard`
- **Setting up the dev environment or packaging** → `build-and-env`
- **Debugging a symptom during training/eval** → `anticipated-traps`
- **Executing the training campaign gate by gate** → `verifiable-reward-campaign`

This skill answers one question only: "is what I'm about to do allowed by the plan, and if not, what do I do?" (Answer: stop and ask.)

## Provenance and maintenance

Grounded in (as of 2026-07-12, before any code exists):
- `plan.md` — target scope, milestones, "the hard parts", Risk 1 (baseline 30–60% band, honest negative result), proof artifacts.
- `CLAUDE.md` — "Hard scope boundaries", "Implementation phases" (gates), episode protocol (schema names only), reward design (gold never observable, penalties only after observed hacking), "Engineering conventions" (zero-torch core, YAML-per-run, determinism), "Known risks / guardrails".
- Departing architect's confirmed answers — the four never-break rules, the full-matrix evidence bar, the ranking of Risk 1 as the hardest bet.

Re-verify: re-read `plan.md` and `CLAUDE.md` and confirm the scope-boundary and phase-gate sections above still match verbatim.
