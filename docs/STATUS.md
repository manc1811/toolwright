# Status

_Last updated: 2026-10-17 (compute plan changed to a GPU server). This page is the one to read first; it is rewritten at the end of every working session._

## Where the project stands

**Phases 0 and 1 are complete. Phase 2 has not started. Nothing has been trained and there are no results.**

| Phase | What | State |
|---|---|---|
| 0 | Scaffold: packaging, pinned deps, lint, types, tests, CI file | Done ([devlog](devlog/00-scaffold.md)) |
| 1 | Environment core: 2 schemas, sandbox, parser, episode loop, 50 seed tasks, transcripts | Done ([devlog](devlog/01-environment-core.md)) |
| 2 | Real verifier + property tests, 5-10 schemas, 300+ tasks, 100-episode hand audit, freeze v0.1 | **Next.** Blocked on decisions 1-3 below |
| 3 | Strong prompted baseline, must land at 30-60% | Not started. First phase that needs a GPU for reported numbers |
| 4 | GRPO loop end to end (pure outcome reward) | Not started |
| 5 | Reward iteration, hacking gallery | Not started |
| 6 | 3 seeds, full eval matrix, from-scratch GRPO appendix | Not started |
| 7 | Optional second domain | Not started |
| 8 | README-as-paper, PyPI, blog | Not started |

## What works today

- `pip install .` in a fresh environment, then a full episode from the README quickstart (10 lines). Checked by `scripts/verify_clean_install.sh`.
- 290 tests pass. Lint, format and strict type checks are clean.
- Both databases build in about half a second and match their pinned fingerprints on Python 3.11, 3.12 and 3.13 and on SQLite 3.45 and 3.53.
- An oracle that submits the gold query is rewarded on all 50 tasks in both languages (100 of 100 episodes).
- Eleven question-blind policies (always answer 0, dump a table, echo the question, and so on) are rewarded on 0 of 1,100 episodes.
- Gold data never appears in anything the model sees, checked with a canary value across every error path.

## What is not true yet

- **The verifier is a strict placeholder and is unaudited.** It is marked `unaudited` in code and in every episode record. No training may run against it.
- CI has never run: the workflow file exists but the repo has no GitHub remote yet.
- The training stack (TRL, vLLM, torch) is pinned in the lockfile but has never been installed or run.
- The Japanese questions were machine-drafted and have not been reviewed by a native reader.
- Nothing is committed to git. The repo is initialised with all files untracked.

## Money

Spent: **$0.00.** Since 2026-10-17 the plan is to run GPU jobs on a dedicated GPU server, so the expected total is **$0**. Paid rental (about $15-45, cap $60) is now only a fallback. Plan and ledger: [`costs.md`](costs.md).

## Decisions needed from Mansi

Ordered by how soon they block work. Detail and options for each are in [`decisions.md`](decisions.md).

| # | Decision | Blocks | Recommendation |
|---|---|---|---|
| 1 | **Verifier comparison rules** (number/text normalisation, float tolerance, what a value answer may look like) | Phase 2 verifier | Approve a written rule table before any comparator code; I will draft it |
| 2 | **Tool-call format vs the trainer.** TRL's built-in multi-turn loop uses the model's native tool-call format and ends the episode on a malformed call. ToolGym's contract is strict fenced JSON with an error message back to the model | Baseline freeze (Phase 3) | Keep the contract, use TRL's `rollout_func` hook, and spend one day proving it on a stub before Phase 4. Risk: that hook is marked experimental |
| 3 | **Task sources and licence.** Spider and BIRD are CC BY-SA 4.0, so adapted questions cannot ship under Apache or MIT | Phase 2 task authoring | Write and synthesise all tasks ourselves; pick Apache-2.0 or MIT for the package |
| 4 | **The name.** `toolgym` is free on PyPI, but an arXiv paper and a Hugging Face organisation already used "ToolGym" | Phase 8, cheaper to change now | Your call. Free alternatives: `turnsql`, `querydojo`, `sqldojo` |
| 5 | **Which schema is held out** for the generalisation test, and how large the held-out split is | Phase 2 suite design | Hold out `hotel`; aim for 150+ held-out tasks so an 8-point gain is detectable |
| 6 | What `inspect_schema()` with no argument returns: table names only (current), or one line of column names per table | Phase 2 freeze | Column overview, so four-table tasks are not turn-limited |
| 7 | Extra task fields (`grounding`, `trap_tags`, `template_id`) beyond the documented record | Phase 2 task authoring | Add them; they cost nothing and make the analysis possible |
| 8 | A pilot run of the untuned model on the 50 seed tasks, on the Mac, before writing 250 more | Phase 2 task authoring | Do it: it shows early whether failures are SQL or tool format |
| 9 | KL penalty: the plan says "KL penalty" and "TRL defaults first", but TRL's default is no KL | Phase 4 | Decide at Phase 4 |
| 10 | Review the 50 Japanese seed questions | Phase 2 | Needs you; no automated check exists |
| 11 | Whether to commit what exists | Nothing | Say the word and I will commit in two phase-scoped commits |
| 12 | **GPU server details**: model and memory, OS and CUDA, install and internet access, job length, remote access | Phase 3 (first GPU work); the pilot run (8) could use it too | Answer when convenient; nothing before Phase 3 needs it |

## Next session, if decisions 1-3 are made

1. Draft and get approval for the verifier rule table.
2. Implement the comparator with Hypothesis property tests.
3. Build the task linter, including the check that every filter in a gold query changes the result.
4. Add schemas three to eight and grow the suite toward 300+ tasks.
5. Build the audit helper and run the 100-episode hand audit together.
