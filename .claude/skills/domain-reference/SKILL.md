---
name: domain-reference
description: Agentic-RL concepts as they apply to Toolwright — the Gym-style env contract for multi-turn tool use (reset/step/obs/reward/done/info when actions are tool calls), verifiable rewards / RLVR, GRPO mechanics (group sampling G=8–16, group-relative advantage, no critic, KL penalty, degenerate all-fail/all-succeed groups), reward shaping terms and their risks, trajectory/episode structure, and the three tool schemas. Use when asking "what does step return", "how does GRPO work here", "why no value model", "what is group-relative advantage", "why programmatic rewards", "what goes in a trajectory", "turn cap", "why 30–60% baseline band", or when explaining any RL concept in Toolwright terms.
---

# Toolwright Domain Reference — Agentic RL As It Applies HERE

Status date: 2026-07-12. **No code exists yet** — only `plan.md` and `CLAUDE.md`. Every path under `toolwright_rl/`, `training/`, `eval/` is the planned layout per CLAUDE.md and is marked **[candidate]**. Nothing below is observed history; failure modes are **anticipated traps**.

This skill teaches the agentic-RL concepts a mid-level engineer typically lacks, mapped onto Toolwright's specific numbers and decisions. It is a reference, not a runbook — for what to build first, see `plan-fidelity`; for interfaces, see `architecture-contract`.

## When NOT to use this skill

| You want | Use instead |
|---|---|
| Which plan decisions are load-bearing / what's out of scope | `plan-fidelity` |
| The planned module interfaces and why they must stay stable | `architecture-contract` |
| How to make the reward non-leaky, audit protocol, leakage tests | `reward-and-verification-discipline` |
| Seeds, held-out splits, what counts as a defensible result | `measurement-and-honesty` |
| Gallery / table / packaging checklists | `artifact-standard` |
| Symptom → cause debugging table | `anticipated-traps` |
| Setting up the venv, pinned deps, packaging | `build-and-env` |
| The gated execution plan for training runs | `verifiable-reward-campaign` |

---

## 1. The Gym-style contract when the "action" is a tool call

Classic Gym: `reset() → obs`, `step(action) → (obs, reward, done, info)`, action = a number or array. In Toolwright the **episode is a conversation** and the **action is a tool call emitted as text**. The contract (planned in `toolwright_rl/core/env.py` **[candidate]**, per CLAUDE.md):

| Contract element | Classic RL meaning | Toolwright meaning (per CLAUDE.md episode protocol) |
|---|---|---|
| `reset(task)` | New episode, initial state | Returns the initial **observation**: system prompt (role, tool definitions, rules) + the question + **schema names only**. Withholding column details is a deliberate design decision — it forces `inspect_schema` calls, making multi-turn behavior *necessary*, not optional. If you ever "helpfully" put full schemas in the reset obs, you have deleted the multi-turn learning problem. |
| `action` | Scalar/array | The model's full text turn containing **one tool call as JSON in a fenced block**. The parser is **strict**: malformed JSON → an *error observation* returned to the model, never a crash, and never a lenient re-parse (lenient parsing is a listed hacking surface — CLAUDE.md's malformed-JSON exploitation failure mode). |
| `obs` (from `step`) | Next state | The tool's real execution result (row-capped), or the parser/executor error message. **Gold SQL and gold results must never appear in any obs, including error text** — that is the project's #1 leakage guardrail. |
| `reward` | Per-step scalar | **0 on every intermediate turn.** The outcome reward (+1/0, verifier-decided) lands only on the terminal step. Optional shaping terms (§4) are the only non-terminal signal, each behind a flag. |
| `done` | Terminal flag | True on `final_answer` **or turn cap — default 8 turns** (CLAUDE.md). The cap matters for RL: it bounds credit-assignment horizon and (via the turn-penalty shaping term) creates efficiency pressure. It's also an eval-fairness constraint — the prompted baseline gets the *same* cap. |
| `info` | Debug dict | Where verifier details, executed-SQL metadata, tool-call stats live — **info is for logging/audit only; it is trainer-and-human-facing, never policy-facing.** Putting verifier verdicts where the rollout code might echo them into the prompt is a leakage bug. |

**Determinism is part of the contract here, not a nicety.** Seeded data generators, deterministic execution, seeded sampling (CLAUDE.md engineering conventions + architect rule 3). In classic Gym, stochastic envs are fine; in Toolwright, nondeterminism breaks the 100-episode reward audit (you can't re-verify what you audited) and breaks the 3-seed comparison (env noise masquerades as seed variance).

**Why Gym-style at all:** it makes the env pip-installable and model-agnostic — `pip install toolwright-rl`, "write your own agent against it in 20 lines" (CLAUDE.md definition of done). The env core has **zero heavyweight deps, no torch** — training lives behind a `[train]` extra. Never import training code from `toolwright_rl/` **[candidate layout]**.

## 2. Verifiable rewards / RLVR — why this project is programmatic-only

**RLVR** (RL with Verifiable Rewards, the DeepSeek-R1 direction named in plan.md) = the reward comes from a **programmatic checker** that can be right or wrong in an auditable way, not from a learned/model-graded preference signal. Two families:

| Reward source | How it fails | Fit for Toolwright |
|---|---|---|
| **Programmatic checker** (execute predicted SQL and gold SQL, compare result sets) | Fails via *specific, findable bugs*: NULL semantics, float tolerance, duplicate-row multisets, order sensitivity, empty-set vs error. Each bug is testable (Hypothesis property tests) and its false-reward rate is *measurable* (the 100-episode manual audit). | **Chosen, by design.** Text-to-SQL was picked precisely because correctness is executable: run both queries, compare results. This is the project's whole premise (plan.md target scope). |
| **Model-graded reward** (LLM judge scores the answer) | Fails via unmeasurable drift, sycophancy, and gradeable-style hacking; you cannot report a false-reward rate you can defend. | **Excluded.** The headline claim ("RL improved success rate by X ± std") is only defensible if the reward's error rate is itself measured and reported — architect answer 3 makes the measured false-reward rate part of the minimum evidence bar. A model-graded reward would make that bar unreachable. |

Toolwright-specific consequences:

- The verifier compares **execution results, never SQL text** (CLAUDE.md). String-matching SQL would punish correct-but-different queries and reward memorized gold text.
- `final_answer` may be a value, not a query — verified against the gold *result set* with tolerant, **documented** scalar/text matching rules. Undocumented tolerance = unauditable reward.
- **The verifier is the training signal.** A verifier bug doesn't just miscount eval — under RLVR it *becomes the objective the policy optimizes*. Anticipated trap: a lenient comparison (e.g., treating empty-set == error) silently trains the policy to produce errors. Hence the non-negotiable rule: no training run against a verifier version that hasn't passed the 100-episode manual audit; re-audit after any comparison-logic change (architect rule 1; audit mechanics live in `reward-and-verification-discipline`).
- **Verifiable ≠ unhackable.** The checker being correct doesn't stop the policy finding degenerate inputs that satisfy it — the anticipated degenerate-query lottery (`SELECT * … LIMIT 1` stumbling into a match). Defenses are in the env, not the checker: data volume 1k–100k rows so guessing can't work, per-episode result-row caps so table dumps can't stumble into matches (CLAUDE.md reward design).

## 3. GRPO mechanics, precisely — and what each piece means for Toolwright

**GRPO (Group Relative Policy Optimization)** = policy-gradient RL where the advantage baseline comes from a *group of sampled rollouts on the same task* instead of a learned value function. The pipeline (planned in `training/rollout.py`, `training/grpo_trl.py` via TRL's `GRPOTrainer`, plus `training/grpo_scratch/` **[candidate]**):

**Step 1 — Group sampling.** For each task in the batch, sample **G rollouts (G=8–16 per CLAUDE.md)** from the current policy — G full multi-turn episodes against the env, generated by vLLM with LoRA weights synced between updates. Each rollout gets a scalar episode reward from the verifier (+ any enabled shaping).

**Step 2 — Group-relative advantage = per-group reward normalization.** For rollout *i* in a group with rewards r₁…r_G:

```
A_i = (r_i − mean(r_group)) / std(r_group)     # groupwise normalization (CLAUDE.md);
                                               # std-normalization is the TRL default as of
                                               # authoring — confirm against the pinned TRL version
```

No critic, no value model, no GAE. The group mean *is* the baseline. This is why GRPO fits the project's budget: no second network to train means 1.5B + LoRA + bf16 fits a 24GB GPU (plan.md budget; CLAUDE.md hard scope). It's also why the from-scratch appendix is tractable — the whole trainer is "normalize rewards within groups, policy-gradient loss + KL," validated against TRL on a toy task (CLAUDE.md phase 6).

**Step 3 — Policy-gradient loss + KL penalty to a reference model.** The loss pushes up log-probs of tokens in above-group-average rollouts, down for below-average, minus β·KL(policy ‖ reference model — the frozen pre-RL Qwen2.5-1.5B-Instruct). What the KL term controls in Toolwright terms:

- It keeps the policy anchored to a model that still *speaks the tool protocol*. The reward only checks the final answer; without KL, the policy can drift into degenerate token distributions that happen to score (an anticipated GRPO pathology per architect answer 4: **KL blowup / reward collapse**). Watch KL on every run — it's in the planned wandb logging list (CLAUDE.md training pipeline) for exactly this reason.
- Practically: KL spiking while reward climbs is the signature of the policy exploiting something (parser, verifier edge case, shaping term) rather than learning SQL — that's a "stop and read transcripts" signal, feeding the hacking gallery.

**The degenerate-group problem — why the 30–60% band is a *training* number, not just an eval gate.** If every rollout in a group gets the same reward (all 0 or all +1), then r_i − mean = 0 for all i: **the entire group contributes zero gradient.** Consequences:

- Task too hard → groups are all-fail → no signal, flat curves. Task too easy → all-succeed → same. With a binary outcome reward, the *expected fraction of mixed groups* is what your effective batch size really is.
- The plan's gate — **baseline must land in the 30–60% success band on held-out tasks, adjust task mix before freezing** (CLAUDE.md Phase 3; architect answer 1) — is usually explained as "headroom for the comparison." It is *equally* the condition for GRPO to get gradient at all: if per-task success is broadly in that range with G=8–16, most groups are mixed. (Caveat: the band is an *aggregate* — an aggregate 30–60% can still hide many all-0%/all-100% tasks, so per-task difficulty stratification matters too.) This is the double duty to remember when tempted to relax the gate.
- Anticipated trap: success rate drifting toward 0% or 100% *during* training silently starves the gradient (a form of reward collapse). Per-difficulty success and reward curves in wandb are the early-warning instruments (CLAUDE.md logging list).
- Corollary for shaping: shaping terms (§4) add within-group reward variance even when outcomes are uniform — which can rescue gradient on hard tasks *or* let process rewards dominate the outcome. That is one concrete reason every term is ablated, not assumed.

**Credit assignment note.** The episode reward is assigned to the whole multi-turn trajectory; GRPO does no per-turn credit. Whether intermediate turns need shaping is an explicit *empirical question* the plan answers by ablation (plan.md hard part 2) — do not pre-decide it.

**Configuration discipline:** every run is a checked-in YAML in `training/configs/` **[candidate]**; start from TRL defaults, change one variable at a time (CLAUDE.md guardrails). GRPO knobs that exist (G, β/KL coefficient, LoRA r=16–32, group size) are also ablation-table rows (plan.md proof artifact 2 lists group size and turn limit).

## 4. Reward shaping — the three planned terms, each flagged, each ablated, each a hacking surface

Outcome reward: **+1 correct final answer, 0 otherwise, verifier decides** (CLAUDE.md). Shaping terms are strictly secondary, each behind a flag, each ablated on/off — the ablation table is part of the minimum evidence bar (architect answer 3). The risks below are **anticipated traps** (architect answer 4: "shaping farming"), not observed:

| Term (per CLAUDE.md) | Intent | Anticipated exploit if mis-sized | Guardrail |
|---|---|---|---|
| **Valid-SQL bonus** — small + for syntactically valid executed queries | Dense signal early, when correct answers are rare and groups are mostly all-fail | Farm the bonus with trivially valid queries (`SELECT 1`) every turn; process reward dominates the 0/+1 outcome and the policy optimizes "emit valid SQL" not "answer the question" | Keep it small relative to +1; the pure-outcome ablation arm is the control; watch tool-call stats in wandb |
| **Schema-inspection credit** — small + for inspecting before first query | Reinforce the intended multi-turn pattern (reset gives schema *names only*, so inspection is genuinely needed) | `inspect_schema` spam for credit — explicitly one of CLAUDE.md's expected failure modes | Credit the *pattern* (inspect-before-first-query, once), not per call; episode-length and tool-call stats reveal spam |
| **Turn penalty** — small − per turn | Efficiency pressure under the 8-turn cap | Backfire: penalize the schema inspection the env's design requires, pushing blind first-turn queries; or push premature `final_answer` guesses | It directly opposes the inspection credit — ablate them independently; report episode-efficiency stats (turns-to-success) either way |

Framing rules and a GRPO detail:

- **Standing anti-hacking rules** (CLAUDE.md reward design; invariants owned by `reward-and-verification-discipline` §1): gold SQL/results never observable by the policy; degenerate-query penalties added only in response to observed hacking, each documented — no speculative penalties; result-row cap per episode.
- **Within-group cancellation:** because advantages are normalized *within* a group, a constant shaping bonus that every rollout earns equally cancels out of the advantage — shaping only shifts gradient where rollouts *differ* on it.
- **Monitoring consequence:** that cancellation limits the damage of a farmable bonus, but it also means "everyone farms it equally" hides in the reward curve — read transcripts, not just curves.

## 5. Trajectory / episode structure — what a stored trajectory must contain

A **trajectory** = the full typed-message record of one episode (planned in `toolwright_rl/core/episode.py`, rendered by `toolwright_rl/render/` **[candidate]**). It serves three consumers with different requirements; storing anything less breaks one of them:

| Consumer | Needs from a stored trajectory |
|---|---|
| **GRPO training** | Every token the policy emitted, in order, with the exact observations interleaved — the loss is over the policy's tokens given the conversation prefix. Rollout storage must preserve the exact prompt/response boundaries. |
| **Replayability / audit** (the 100-episode reward audit; determinism rule) | task id + env/data seed + verifier version + turn-by-turn: raw model output, parsed tool call (or parse error), executor result, per-turn shaping events, terminal reward, and `info` (verifier verdict detail). Given the seeds, re-running must reproduce it bit-for-bit — otherwise the audit can't certify the reward. |
| **The hacking gallery** (the most senior artifact — plan.md; architect answer 5) | A human-readable rendered transcript (markdown/HTML) checked into `docs/gallery/` **[candidate]** *at the moment it's found* — CLAUDE.md: transcripts are perishable. A gallery entry is a post-mortem: transcript → root cause → reward/verifier fix → retrain delta. If your trajectory format can't produce that rendering, it's incomplete. |

Structure per CLAUDE.md's protocol: system prompt (role, tools, rules) → question + schema names → alternating [model tool-call turn ↔ env observation] up to the 8-turn cap → terminal `final_answer` or truncation → verifier verdict + reward. wandb sampling of transcripts every N steps (CLAUDE.md logging) is the routine channel by which hacking gets *seen* — treat trajectory logging as a first-class feature, not debug output.

## 6. Tool schemas — the three tools and strict parsing

Planned registry in `toolwright_rl/core/tools.py` **[candidate]**, per CLAUDE.md:

| Tool | Signature (per CLAUDE.md) | Env behavior | RL-relevant consequence |
|---|---|---|---|
| `execute_sql(query)` | one SQL string | Sandboxed read-only SQLite: statement whitelist (SELECT/WITH only), per-query timeout, row-limit cap, resource guard (`executor.py` **[candidate]**) | The row cap is an anti-hacking measure (no table-dump lottery), and the whitelist means the policy cannot mutate state — episodes stay independent, which group sampling assumes |
| `inspect_schema(table?)` | optional table name | Returns real schema details | Exists because `reset` withholds them; target of the inspection credit and of the anticipated spam exploit |
| `final_answer(answer)` | value or short answer | **Terminal** — ends the episode, triggers the verifier | The only reward-bearing action; tolerant matching rules for value answers must be documented (§2) |

Parsing contract (the protocol as an *interface* is owned by `architecture-contract` §3): the tool call is **JSON in a fenced block; the parser is strict; malformed input = error observation, not a crash and not a lenient guess**. Why strictness is an RL decision, not a style choice: any leniency (accepting near-JSON, auto-repairing quotes) is a gradient the policy can descend — CLAUDE.md lists malformed-JSON exploitation of parser leniency as an expected failure mode (owner ranks it below the degenerate-query and shaping traps, but it's real). The error observation, like all observations, must never leak gold data. Parser edge cases get dedicated unit tests in Phase 1 **[candidate]**.

The prompted baseline uses the *same* tools, same strict parser, same 8-turn cap — tool-schema changes after the baseline freeze would silently invalidate the comparison (architect rule 2: never weaken/alter the baseline setup post-freeze).

## Provenance and maintenance

Grounded in, and only in:
- **plan.md** — one-line pitch, target scope, architecture block, "hard parts" 1–4, proof artifacts, Risk 1 (30–60% band), budget (24GB / 1.5B).
- **CLAUDE.md** — episode protocol (schema-names-only reset, strict JSON parser, 8-turn default cap), verifier spec, reward design (three shaping terms + anti-hacking rules), training pipeline (G=8–16, TRL GRPOTrainer, LoRA r=16–32, KL to reference, vLLM rollouts, from-scratch appendix), eval spec, engineering conventions, guardrails.
- **Architect answers (2026-07-12)** — 30–60% gate as the hardest bet's defense; the four never-break rules; the full-matrix evidence bar; the anticipated failure modes (degenerate-query lottery, shaping farming, GRPO pathologies incl. degenerate groups, parser leniency ranked lower).
- Standard GRPO/RLVR mechanics (group-relative advantage formula, zero-gradient degenerate groups, KL anchoring, RLVR definition) are domain knowledge, applied to the plan's numbers — no Toolwright-specific behavior in this file has been observed, because no code exists yet (2026-07-12).

Re-verify: `grep -nE "G=8|8 turns|turn cap|30–60|r=16|KL|shaping|inspect_schema|final_answer" /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/CLAUDE.md /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/plan.md` — if the numbers or protocol lines have changed, update the matching sections here.
