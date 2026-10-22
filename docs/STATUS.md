# Status

_Last updated: 2026-10-22, end of the "ready to train" session. This page is the one to read first; it is rewritten at the end of every working session._

## Where the project stands

**Everything needed to train is built and tested on the Mac. Nothing has been trained on a GPU, and there are no reportable results.** The GPU run is reduced to commands in [`RUN_ON_GPU.md`](RUN_ON_GPU.md). Two gates only Mansi can clear stand before any reportable training: the 100-episode verifier hand audit, and a native reading of the Japanese questions.

| Phase | What | State |
|---|---|---|
| 0 | Scaffold | Done |
| 1 | Environment core | Done |
| 2 | Verifier + property tests, task suite, hand audit, freeze | **Partly done.** Verifier 0.2.0 with the approved rules, property-tested. Predicate-drop lint. Development freeze `v0.1-dev` (50 tasks, 30 train / 20 eval, hashed). **Not done:** 5-10 schemas and 300+ tasks, the held-out schema, the hand audit |
| 3 | Strong prompted baseline in the 30-60% band | **Harness built; one pilot run** on the Mac: 14/40 (35%), not reportable. Prompt not yet tuned |
| 4 | GRPO end to end | **Built and smoke-tested** on CPU (tiny model: run, interrupt, resume) and on MPS (Qwen2.5-0.5B, 3 steps; all rewards 0 at that size, so no learning signal). Not run on a GPU |
| 5 | Reward iteration, hacking gallery | **Pre-training adversarial gallery done** ([`reward_hacking_gallery.md`](reward_hacking_gallery.md)); training-time gallery ([`gallery/`](gallery/)) waits for training |
| 6-8 | Rigor pass, optional domain, deliverables | Not started |

## What works today

- 418 tests pass; ruff, format and strict mypy are clean, both with and without the training stack installed.
- Verifier 0.2.0: one comparator, gold-driven tolerances, [`verifier_rules.md`](verifier_rules.md). A mutation check confirmed the tests catch four injected bugs.
- Split `v0.1-dev`, eval-set SHA-256 `204caf2e...`, enforced at load time and pinned in a test.
- 42 reward-hacking attacks (about 30,000 episodes) run as tests on every commit. Two hacks fixed, one known vulnerability (KV-1) guarded and monitored.
- `scripts/evaluate.py`: resumable evaluation of a base model or a LoRA adapter.
- `training/grpo.py`: GRPO with TRL's `rollout_func`, keeping the strict tool-call contract; checkpoints, resume, clean time limits; refuses an unaudited verifier unless told, then stamps the run not reportable.
- `scripts/results_table.py`: the final table, which refuses incomparable runs.

## What is not true yet

- **The verifier is unaudited.** No reportable training until the hand audit.
- **The eval split has 20 tasks.** Fine for checking the pipeline; useless for a result.
- **KV-1:** 9 tasks have answers a constant small-integer guess can hit.
- **The baseline prompt is untuned.** The plan requires a strong baseline.
- **Nothing has run on a GPU.** Memory and time there are estimates.
- No vLLM rollout backend.
- CI has never run (no GitHub remote).
- The Japanese questions are unreviewed.
- The skill files in `.claude/skills/` still describe a project with no code.

## Money

Spent: **$0.00.**

## Decisions needed from Mansi

| # | Decision | Blocks |
|---|---|---|
| 1 | Do the 100-episode verifier hand audit (helper not yet built: next session) | Any reportable training |
| 2 | Review the Japanese questions | Phase 2 freeze |
| 3 | O-3 task sources and licence; O-5 held-out schema; O-6 `inspect_schema()` listing; O-7 extra task fields | The 300+ task suite |
| 4 | O-12 GPU server details, and the TODO list at the top of [`RUN_ON_GPU.md`](RUN_ON_GPU.md) | The first GPU run |
| 5 | O-4 the name; O-10 re-seeded data; O-11 what counts toward the training-time gallery | Later phases |

## Next session

1. Build the audit helper and do the 100-episode hand audit together.
2. Tune the baseline prompt on train tasks only.
3. Grow the suite (new schemas, held-out schema, 300+ tasks), rewrite the 9 KV-1 tasks, re-run the hacking suite, freeze `v0.2`.
4. First session on the GPU server: `RUN_ON_GPU.md` steps 1-6.
