---
name: architecture-contract
description: The planned Toolwright structure and WHY — package layout (toolwright_rl/envs/sql, core, render, training, eval), the Gym-like env API (reset/step), the three tools (execute_sql, inspect_schema, final_answer), the strict JSON tool-call protocol, verifier contract, and reward-term flags. Consult before creating any file or module, when asking "where does this code go", "what's the env API", "how do tool calls work", "tool call format", "what interface does the verifier expose", "can I change this interface", "add a dependency to the env", or when refactoring anything that other components depend on. Also lists the known-weak points of the design.
---

# Toolwright Architecture Contract

**STATUS (2026-07-12): NO CODE EXISTS YET.** Everything below — every path, module, interface, and default — is **[candidate]**: it is the *planned* layout per CLAUDE.md and plan.md, not verified against running code. That label applies to this entire document; it is not repeated line-by-line. What is NOT tentative: the *decisions* and *reasons* below are load-bearing commitments. Build to them; if you believe one is wrong, stop and consult `plan-fidelity` before diverging.

## What this contract is for

Two deliverables share one repo: (1) `toolwright_rl`, a pip-installable Gym-style multi-turn text-to-SQL environment over SQLite with programmatically verifiable rewards, and (2) a GRPO/RLVR training pipeline (TRL `GRPOTrainer` + LoRA, Qwen2.5-1.5B-Instruct primary, vLLM rollouts) evaluated against a strong prompted baseline. The environment is the publishable core; the trainer is a consumer of it. Every layout decision below flows from that split.

## Package layout and why each piece exists

Planned layout per CLAUDE.md. Do not invent sibling directories; if something doesn't fit, that's a design conversation, not a new folder.

| Path | What it is | Why it exists (the reason, not just the contents) |
|---|---|---|
| `toolwright_rl/envs/sql/schemas/` | 5–10 SQLite schemas (e-commerce, HR, transit, library, clinic…), each with a **deterministic seeded data generator** producing 1k–100k rows | Data volume is an anti-hacking measure: with real row counts, `SELECT *`/table-dump guessing can't stumble into result matches. Determinism makes every episode reproducible. |
| `toolwright_rl/envs/sql/tasks/` | 300–500 tasks as YAML/JSON: `{question_en, question_ja, schema_id, gold_sql, difficulty_tag}` | Tasks are data, not code — the suite must be freezable, splittable (train/held-out/held-out-schema), and auditable. Sources: hand-written seeds + license-checked Spider/BIRD adaptations + LLM-synthesized-then-gold-execution-verified. JA questions are proper Japanese phrasings (owner's niche), not machine translation. |
| `toolwright_rl/envs/sql/executor.py` | Sandboxed SQLite execution: read-only connection, statement whitelist (SELECT/WITH only), per-query timeout, row-limit cap, resource guard | The policy emits arbitrary text that gets executed. The sandbox is what makes that safe AND what makes rewards hard to farm (row cap = dumping tables can't match gold). |
| `toolwright_rl/envs/sql/verifier.py` | **THE critical component.** Compares execution results of model answer vs gold SQL | Isolated in one file because it must be property-tested (Hypothesis) and manually audited independently of everything else. A buggy verifier silently corrupts all training downstream — "the verifier is the project" (CLAUDE.md guardrail). |
| `toolwright_rl/core/episode.py` | Episode loop + typed message protocol | The multi-turn state machine, separate from the Gym facade so it can be tested with a mock model in CI without a GPU. |
| `toolwright_rl/core/env.py` | Gym-like API: `reset(task) → obs`; `step(action) → obs, reward, done, info` | The stable public surface strangers program against (`pip install toolwright-rl`, agent in <20 lines). Familiar Gym shape = zero learning curve. |
| `toolwright_rl/core/tools.py` | Tool registry: `execute_sql(query)`, `inspect_schema(table?)`, `final_answer(answer)` | Tools defined in one registry so the system prompt's tool docs, the parser, and the executor can never drift apart. |
| `toolwright_rl/render/` | Episode → readable transcript (markdown/HTML) | Exists specifically to feed the reward-hacking gallery — the project's most senior artifact. Transcripts are perishable; rendering must be cheap and immediate. |
| `training/rollout.py` | Batched episode generation with vLLM; policy LoRA weights synced to vLLM between updates; group sampling G=8–16 rollouts per task | GRPO needs *groups* of rollouts per task for group-relative advantage; vLLM makes that fast (owner's day-job strength, deliberately reused). |
| `training/grpo_trl.py` | TRL `GRPOTrainer` config: LoRA r=16–32, bf16, group-relative advantage, KL penalty to reference model | The workhorse trainer. TRL defaults first, one variable at a time. |
| `training/grpo_scratch/` | Minimal from-scratch GRPO (groupwise reward normalization advantage; policy-gradient loss + KL), validated against TRL on a toy task | The "I can build the trainer, not just call it" appendix. Kept separate so it never contaminates real runs. |
| `training/configs/` | Every run is a checked-in YAML; no untracked experiments | Reproducibility rule: no number appears in docs without a traceable config + wandb link. |
| `eval/` | Splits (train / held-out stratified by schema+difficulty / one fully held-out schema), strong prompted baseline, reporting matrix | Separated from training because the baseline and eval suite are **frozen** artifacts — nothing in training may touch them after freeze (see `measurement-and-honesty`). |

Note the top-level split: `training/` and `eval/` are **outside** `toolwright_rl/`. That is deliberate — see dependency rule below.

## Interfaces that must stay stable once built

These are the contract. Once code exists and anything downstream (baseline agent, trainer, external users) is built against them, changing any of these requires a stop-and-ask (see `plan-fidelity`).

### 1. Env API (Gym-like)

- `reset(task) → obs`
- `step(action) → obs, reward, done, info`
- `reset` observation contains: system prompt (role, tool definitions, rules) + the question + **schema names only** — no columns, no data.
- Episode ends on `final_answer` or turn cap (default 8 turns).
- Deterministic end to end: seeds, data, execution.

### 2. The three tools — exactly three

| Tool | Signature | Behavior |
|---|---|---|
| `execute_sql` | `execute_sql(query)` | Runs through the executor sandbox; returns real, row-capped results |
| `inspect_schema` | `inspect_schema(table?)` | Returns schema detail for a table (or listing) |
| `final_answer` | `final_answer(answer)` | Ends the episode; answer goes to the verifier |

No fourth tool without a plan change. The tool set is part of what the RL policy learns; adding tools mid-project invalidates trained checkpoints and the frozen baseline prompt.

### 3. Tool-call protocol: strict JSON in a fenced block

- Model emits one tool call per turn as JSON inside a fenced code block.
- Parser is **strict**: malformed output produces an **error observation returned to the model** — never a crash, never a lenient best-effort parse.
- Why strict: parser leniency is itself an anticipated reward-hacking surface (malformed-JSON exploitation is listed in CLAUDE.md's expected failure modes). Why error-not-crash: a 1.5B model *will* emit garbage; the episode must survive it and let the model recover within its turn budget.

### 4. Verifier contract

- Compares **execution results** of the model's answer vs the gold SQL. **Never string-matches SQL text** — many different queries are correct, and text matching would both punish valid answers and invite format gaming.
- The full comparison semantics (order sensitivity, type normalization, NULLs, duplicate multisets, empty-set vs error) and the hardening regime (property tests, audits) are owned by `reward-and-verification-discipline` §3 — consult it for anything beyond the interface facts here.
- `final_answer` may be a scalar/short text answer rather than a query — verified against the gold result set with tolerant matching under **documented** rules.
- Gold SQL and gold results are **NEVER observable by the policy** — not in prompts, not in error messages, not in tool outputs. This is an absolute (see `reward-and-verification-discipline`).

### 5. Reward terms — each behind a flag

| Term | Sign | Flag-gated? |
|---|---|---|
| Outcome: verifier says correct | +1 / 0 | Primary; always on |
| Valid-SQL bonus | small + | Yes — ablated on/off |
| Schema-inspection credit (inspect before first query) | small + | Yes — ablated on/off |
| Turn penalty | small − per turn | Yes — ablated on/off |
| Degenerate-query penalties | − | Added ONLY in response to observed hacking, each documented as a gallery entry |

Why flags are structural, not optional: the ablation table (each shaping term on/off) is part of the minimum evidence bar for any baseline-vs-RL claim. A shaping term that can't be switched off can't be ablated and therefore can't ship.

## Key decisions and their WHY

| Decision | Why |
|---|---|
| `reset` gives **schema names only** | Forces `inspect_schema` use — an explicit design decision to make multi-turn behavior *necessary*, so the project actually exercises multi-turn credit assignment instead of degenerating into one-shot text-to-SQL. |
| Env core has **zero heavyweight deps** (no torch in `toolwright_rl/`); training deps live in a `[train]` extra | `pip install toolwright-rl` must work standalone — the OSS-credibility artifact. Also keeps env tests CPU-only and CI-friendly. Consequence: nothing under `toolwright_rl/` may import torch, trl, vllm, or peft. `training/` and `eval/` may depend on `toolwright_rl/`; never the reverse. |
| Read-only SQLite + SELECT/WITH whitelist + timeout + row cap | Safety (policy-generated SQL is untrusted input) and anti-hacking (row cap means table dumps can't accidentally contain the gold result). |
| Deterministic seeded data generators, 1k–100k rows per schema | Reproducibility ("determinism is sacred" — no unseeded randomness, no time-dependent behavior anywhere in env or eval) plus scale as a defense: with realistic row counts, `SELECT *`/`LIMIT 1` lottery answers can't reliably match. |
| Verifier compares results, never SQL text | Correctness has many SQL spellings; text-matching would be both a false-negative machine and a gameable target. |
| Python 3.11+, typed; tests include a mock-model integration episode in CI | Env quality is provable without a GPU; the environment's credibility is what makes the RL results credible. |

## Known-weak points (state these plainly; all are **anticipated traps**, none observed — no code exists)

1. **Verifier edge cases.** NULL semantics, float comparison/normalization, duplicate-row multisets, order sensitivity detection, and empty-set-vs-error distinction are exactly where silent false rewards live. Mitigation is already in the plan and is non-negotiable: Hypothesis property tests over comparison logic + a ≥100-episode manual reward audit before any training run and after ANY change to comparison logic, with the false-reward rate measured and reported. See `reward-and-verification-discipline`.
2. **LoRA-weight sync between trainer and vLLM.** `rollout.py` must push updated policy LoRA weights into the vLLM engine between updates. If sync silently fails or lags, rollouts come from a stale policy and GRPO advantages are computed against the wrong distribution — a hard-to-spot corruption. Mechanism is [open]: no sync code exists yet; design it with an explicit staleness check.
3. **Tolerant `final_answer` scalar/text matching.** "Tolerant" is a leniency dial, and leniency is a reward-leak surface. The rules must be written down before implementation and audited like the rest of the verifier; every tolerance (rounding, whitespace, case, formatting) widens what counts as "correct." Exact rules are [open].
4. **JA question authenticity.** JA questions must be proper Japanese phrasings, not machine-translated boilerplate — the JA/EN split is a headline result and the owner's niche. Weak JA data quietly turns that split into noise. There is no automated check for this; it is a human-review obligation at task-authoring time.

## When NOT to use this skill

| You actually want | Use instead |
|---|---|
| Scope boundaries, load-bearing plan decisions, "may I diverge?" | `plan-fidelity` |
| What GRPO/RLVR/verifiable-reward concepts *mean* here | `domain-reference` |
| Designing/auditing the reward itself, leak detection | `reward-and-verification-discipline` |
| Seeds, splits, honest reporting rules | `measurement-and-honesty` |
| Defensibility checklist for gallery/table/package | `artifact-standard` |
| Setting up the dev env, packaging, pinned deps | `build-and-env` |
| Debugging a symptom ("reward collapsed", "KL blew up") | `anticipated-traps` |
| The gated execution plan for training campaigns | `verifiable-reward-campaign` |

## Provenance and maintenance

- **Grounded in:** CLAUDE.md §Architecture (package tree, episode protocol, verifier spec, reward table, training/eval layout), §Engineering conventions (zero-heavyweight-deps, `[train]` extra, determinism), §Known risks/guardrails; plan.md §Architecture, §The hard parts (verifier correctness, reward hacking); architect answers #2 (determinism sacred, verifier audit rule) and #4 (anticipated failure modes, parser-leniency ranking).
- **As of 2026-07-12 no code exists** — the whole document is [candidate]. Once Phase 0/1 lands, re-verify the tree against reality: `ls -R /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/toolwright_rl` and diff against the layout table above; update anything that diverged and drop the [candidate] banner for parts that now exist.
