# CLAUDE.md — Toolwright: Agentic-RL Environment + GRPO Training with Verifiable Rewards

## What this project is

Toolwright is (1) a pip-installable, Gym-style **multi-turn tool-use environment** — natural-language questions answered by executing SQL against real SQLite databases, with **programmatically verifiable rewards** — and (2) a **GRPO/RLVR training pipeline** that trains a small model (1.5–3B) against that environment, evaluated honestly against a *strong* prompted baseline. It is a **portfolio project** for a senior AI Engineer role.

The owner (Mansi) has production preference-tuning experience (SFT, PPO, DPO, ORPO via Axolotl/LLaMA-Factory, TRL) — that is training against *static preference data*. This project proves the next-tier skill: **environment-based RL with verifiable rewards** — environment design, reward design, verifier engineering, multi-turn credit assignment, and **reward-hacking defense**. The single most valuable artifact is the **reward-hacking gallery**: real training episodes where the model cheated, with diagnosis and the reward/verifier fix, documented like case studies. An honest negative result (RL fails to beat a strong baseline at this scale, analyzed rigorously) is an acceptable outcome; a rigged win over a strawman baseline is a failure.

Bilingual angle (owner's niche): the task suite includes **Japanese-language questions** over the same schemas; results are reported with a JA/EN split.

## Hard scope boundaries (do not violate)

- **Policy models:** Qwen2.5-1.5B-Instruct primary; 3B stretch. Nothing larger. LoRA + bf16; must fit training on a 24GB GPU (short cloud A100 bursts acceptable for speed, same code).
- **One domain done deeply:** text-to-SQL over SQLite. A second domain (sandboxed file-ops via MCP-style tools) is an explicitly optional stretch — do not start it until the SQL domain is fully done (trained, ablated, written up).
- **Algorithms:** GRPO via TRL's `GRPOTrainer` as the workhorse; plus a small **from-scratch GRPO implementation** (group-relative advantage, no critic) as an educational appendix validated against TRL on a toy task. No PPO/critic training runs, no full-parameter training.
- **No web agents, no browsing, no massive task suites, no multi-node.**

## Architecture

### The environment (`toolwright_rl/` — the reusable, publishable core)

```
toolwright_rl/
  envs/sql/
    schemas/        5–10 SQLite schemas, varied domains (e-commerce, HR, transit,
                    library, clinic…), each with deterministic seeded data generators
                    (data volume enough that SELECT-* guessing can't work: 1k–100k rows)
    tasks/          300–500 tasks as YAML/JSON: {question_en, question_ja, schema_id,
                    gold_sql, difficulty_tag}
                    sources: hand-written seeds + adapted Spider/BIRD subsets (license-check)
                    + LLM-synthesized then HUMAN/GOLD-EXECUTION-verified; JA questions are
                    proper Japanese phrasings, not machine-translated boilerplate
    executor.py     sandboxed SQLite execution: read-only connection, statement whitelist
                    (SELECT/WITH only), per-query timeout, row-limit cap, resource guard
    verifier.py     THE critical component — see "Verifier" below
  core/
    episode.py      episode loop + typed message protocol (see below)
    env.py          Gym-like API: reset(task) → obs; step(action) → obs, reward, done, info
    tools.py        tool registry: execute_sql(query), inspect_schema(table?), final_answer(answer)
  render/           episode → readable transcript (markdown/HTML) for the hacking gallery
```

**Episode protocol.** `reset` yields: system prompt (role, tool definitions, rules) + the question + schema *names only* (forcing `inspect_schema` use — an explicit design decision to make multi-turn behavior necessary). Each `step`: model emits a tool call (JSON in a fenced block; parser is strict, malformed = error observation, not a crash); env executes and returns real results (row-capped). Episode ends on `final_answer` or turn cap (default 8 turns). Everything (seeds, data, execution) is deterministic for reproducibility.

**Verifier (`verifier.py`).** Compares execution results of the model's answer vs the gold SQL — never string-matches SQL text:
- result-set comparison: order-insensitive by default (order-sensitive iff gold has ORDER BY), type normalization (int/float/decimal, date formats), NULL semantics, duplicate-row multiset semantics, empty-set vs error distinction
- `final_answer` may be a value/short answer rather than a query — verified against the gold result set with tolerant scalar/text matching (documented rules)
- **hardening is non-negotiable:** property-based tests (Hypothesis) over the comparison logic; plus a manual audit protocol — hand-audit ≥100 episodes' reward assignments before any training run and after any verifier change; track and report the false-reward rate. A buggy verifier silently corrupts all training downstream.

### Reward design (the core IP — every term must be ablated)

```
outcome reward (primary):  +1 correct final answer, 0 otherwise (verifier decides)
process shaping (each behind a flag, ablated on/off):
  valid-SQL bonus          small + for syntactically valid executed queries
  schema-inspection credit small + for inspecting before first query
  turn penalty             small − per turn (efficiency pressure)
anti-hacking measures:
  gold SQL and gold results are NEVER observable by the policy
  degenerate-query penalties added ONLY in response to observed hacking (document each)
  per-episode result-row cap so dumping tables can't stumble into matches
```

**Expected (welcome) failure modes to catch and document:** `SELECT *`-spam lottery answers; shaping-farming (inspect-schema spam for credit); memorizing schema quirks instead of reading the question; malformed-JSON exploitation of parser leniency. Each becomes a gallery entry: transcript → why reward leaked → fix → retrain delta.

### Training pipeline (`training/`)

```
training/
  rollout.py     batched episode generation with vLLM as the generation engine
                 (owner's day-job strength — reuse it; policy LoRA weights synced to
                 vLLM between updates), group sampling: G rollouts per task (G=8–16)
  grpo_trl.py    TRL GRPOTrainer config: LoRA (r=16–32), bf16, group-relative advantage,
                 KL penalty to reference model
  grpo_scratch/  minimal from-scratch GRPO (advantage = groupwise reward normalization;
                 policy-gradient loss + KL) validated against TRL on a toy task —
                 the "I can build the trainer, not just call it" appendix
  configs/       every run is a checked-in YAML; no untracked experiments
  logging: wandb (or tensorboard) — reward curves, per-difficulty success, episode lengths,
           tool-call stats, KL, plus sampled transcripts every N steps for hacking review
```

### Evaluation (`eval/`)

- **Splits:** train/held-out task split (stratified by schema + difficulty); additionally one **fully held-out schema** never seen in training (generalization probe).
- **Prompted baseline (must be STRONG):** same base model with best-effort prompting — tool docs, 2–3 few-shot episodes, self-correction on execution errors, same turn cap. Tune the baseline prompt seriously before any RL comparison; beating a strawman proves nothing.
- **Reporting:** success rate on held-out tasks — baseline vs RL — with **3 training seeds**, mean ± std; JA vs EN split; per-difficulty and held-out-schema breakdowns; ablation table (each shaping term on/off); episode-efficiency stats (turns to success).
- Optional upper-bound reference: a frontier API model prompted on the same tasks (context only, not the comparison target).

## Implementation phases (ordered; no dates)

Each phase ends with tests green + a `docs/devlog/NN-*.md` entry recording findings (feeds the final report).

1. **Phase 0 — Scaffold:** package layout above, ruff+pytest+CI (env tests are CPU-only — CI-friendly), pinned deps, wandb wiring.
2. **Phase 1 — Environment core:** 2 schemas + seeded data generators, executor sandbox, episode loop + strict tool-call parser, Gym API, ~50 seed tasks, transcript renderer. Unit tests for parser edge cases and executor guards.
3. **Phase 2 — Verifier + task suite:** full comparison logic + Hypothesis property tests; grow to 5–10 schemas / 300+ tasks (EN+JA); run the 100-episode manual reward audit with a scripted audit helper; fix everything found; freeze env v0.1.
4. **Phase 3 — Strong prompted baseline:** build + tune the few-shot/self-correction baseline; establish honest baseline numbers on the held-out split. **Gate: task difficulty must land the baseline in the 30–60% success band** — if outside, adjust task mix *now* (headroom by design) and re-freeze.
5. **Phase 4 — GRPO end-to-end:** vLLM rollout engine + TRL GRPOTrainer + LoRA on 1.5B; pure outcome reward only; get the loop running and curves logged, even if flat. One variable at a time from here.
6. **Phase 5 — Reward iteration:** review sampled transcripts every run; catch hacking; fix reward/verifier; retrain; **write the gallery entries as they happen** (they are perishable — capture transcripts immediately). Ablate shaping terms. Reach a real improvement over baseline (or characterize why not).
7. **Phase 6 — Rigor pass:** best recipe × 3 seeds; full eval matrix (JA/EN, difficulty, held-out schema); from-scratch GRPO appendix validated on toy task.
8. **Phase 7 — (Optional stretch) MCP file-ops domain** — only if Phase 6 is fully complete.
9. **Phase 8 — Deliverables:** README-as-paper (motivation → env design → reward design → hacking gallery → results ± std → ablations → limitations); package `toolwright_rl` for PyPI with a quickstart ("write your own agent against it in 20 lines"); blog draft `docs/blog.md` ("What GRPO taught my 1.5B model about SQL — and how it cheated first").

## Engineering conventions

- Python 3.11+, typed; env core has zero heavyweight deps (no torch in `toolwright_rl/` itself — it must be pip-installable standalone; training extras live in `[train]` extra).
- Determinism everywhere: seeded data gen, seeded sampling in eval, pinned model revisions.
- Every training run = a committed YAML config + wandb link recorded in `docs/runs.md`; no numbers in docs without a traceable run.
- Transcripts of notable episodes checked into `docs/gallery/` as rendered markdown at the moment they're found.
- Tests: parser, executor guards, verifier properties, episode loop; a tiny mock-model integration test runs the full episode loop in CI without a GPU.

## Definition of done

- `pip install toolwright-rl` works standalone; a stranger can run a prompted agent against it in <20 lines from the README quickstart.
- Verifier property-tested + audited (false-reward rate reported).
- GRPO-trained 1.5B vs strong prompted baseline: held-out results with 3 seeds, JA/EN split, ablation table — honest, whatever the outcome.
- Reward-hacking gallery with ≥3 substantive documented cases (symptom → diagnosis → fix → delta).
- From-scratch GRPO appendix validated vs TRL on the toy task.
- README-as-paper + blog draft complete.

## Known risks / guardrails for Claude sessions

- **The verifier is the project.** Never train against an unaudited verifier; re-audit after any change to comparison logic.
- **Never let gold SQL/results leak** into anything the policy can observe (prompts, error messages, tool outputs).
- **Do not weaken the baseline** to make RL look good; do not tune the baseline down or cherry-pick eval tasks. If RL loses, analyze why — that writeup is still a win.
- **One variable at a time** in training; resist multi-change experiment loops when a run disappoints.
- **Do not start the file-ops domain** or scale model size until the SQL domain + rigor pass are complete.
- 24GB GPU is the budget envelope for training; if memory pressure bites at 3B, drop to 1.5B rather than renting big iron.
- Capture hacking transcripts the moment they appear — they are the most valuable artifact and easy to lose.
