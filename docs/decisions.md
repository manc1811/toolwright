# Decision log

Every design decision, why it was made, and whether it is settled. Three kinds of status:

- **Settled**: inside what `CLAUDE.md` and `plan.md` allow; made and implemented.
- **Needs sign-off**: goes beyond or reinterprets the plan. Implemented provisionally where work could not proceed without it; reversible until env v0.1 is frozen.
- **Open**: not decided; the owner chooses.

Nothing is frozen until the end of Phase 2. Any item here can still be changed cheaply.

## Open: needs the owner

### O-1. Verifier comparison rules
The Phase 2 verifier needs written rules for: integer vs float equality, float tolerance, text normalisation (NFKC, full-width vs half-width), date formats, and exactly what a value answer may look like. `CLAUDE.md` says "tolerant scalar/text matching (documented rules)" without giving them. Every tolerance widens what counts as correct, so the rules should be approved before the comparator is written. A proposed rule table with the failure mode of each rule is in [`research/design-brainstorm.md`](research/design-brainstorm.md) section 5.

### O-2. Tool-call format vs the trainer
Found on 2026-10-03 ([`research/training-stack.md`](research/training-stack.md) section 1).

- TRL 1.14.1's `GRPOTrainer` supports multi-turn environments natively, but that loop uses the model's native chat-template tool calls, and a malformed call silently ends the episode.
- ToolGym's contract is strict JSON in a fenced block, a malformed call returns an error message to the model, and `final_answer` ends the episode.

| Option | Cost |
|---|---|
| **A. Keep the contract, use TRL's `rollout_func`** (we run the episode loop, hand TRL token ids, log-probs and a mask) | The hook is marked experimental upstream; token bookkeeping becomes our job |
| B. Switch to native tool calls and TRL's `environment_factory` | Least code, but malformed calls end episodes, the parser-leniency failure mode disappears, and it changes the documented protocol |

Recommendation: A, with a one-day spike on a two-turn stub environment before Phase 4. This must be decided before the baseline is frozen in Phase 3, because the baseline uses the same format.

Related: Qwen2.5 has its own native tool-call syntax, so a fenced-JSON protocol works against the model's prior and could make the baseline look weaker than it should. The pilot run (O-8) would measure the parse-failure rate.

### O-3. Task sources and licence
Spider and BIRD are both CC BY-SA 4.0 (BIRD's databases carry mixed licences including GPL). Adapted questions, including Japanese translations, cannot be relicensed Apache or MIT. `CLAUDE.md` lists "adapted Spider/BIRD subsets (license-check)" as one source.

Recommendation: use Spider and BIRD for question patterns only; write and synthesise every task ourselves on our own schemas. Then the wheel has one licence. The package licence itself (Apache-2.0 or MIT) is also undecided; no `LICENSE` file exists yet.

### O-4. The name
`toolgym` returns 404 on PyPI (free). But arXiv 2601.06328 v1 was titled "ToolGym" (renamed "C-World" in v2), a `ToolGym` Hugging Face organisation is live, and two small GitHub repos use the name, one with a near-identical pitch. Free alternatives checked: `turnsql`, `querydojo`, `sqldojo`. Renaming costs minutes now and much more after publication.

### O-5. Held-out schema and held-out size
The fully held-out schema should be chosen before it is used for anything, including few-shot examples. Proposed: `hotel`. Separately, at a 45% success rate a single measured rate has a 95% interval of about ±13 points with 60 tasks, ±10 with 100, ±8 with 150. A suite near the top of the 300-500 band with 150+ held-out tasks, plus paired per-task comparison, is what makes a realistic gain detectable.

### O-6. `inspect_schema()` with no argument
Currently returns table names only (the narrowest reading of "schema detail for a table (or listing)"). That forces one call per table, so a four-table task spends half its eight turns inspecting. Alternative: one line per table listing column names, no types. Reset would still give names only.

### O-7. Extra task fields
The documented task record is `{question_en, question_ja, schema_id, gold_sql, difficulty_tag}`. Implemented exactly that plus `id`. Proposed additions: `grounding` (does the task need the schema read, or a data probe), `trap_tags`, `template_id`. Also proposed: optional per-language gold SQL, for tasks whose natural answer is a name that exists in both languages (worked around in the seed tasks by asking for IDs and codes).

### O-8. Pilot run on the seed tasks
Run the untuned model on the 50 seed tasks (free, on the Mac, 4-bit build) before authoring the rest, to see the per-task success spread and whether failures are SQL or tool format. This is earlier than the Phase 3 baseline and is a development measurement, never a reported number.

### O-9. KL penalty at Phase 4
`GRPOConfig.beta` defaults to 0.0 (no KL term) and `loss_type` to `"dapo"`. The plan says both "KL penalty to reference model" and "TRL defaults first". Those now disagree. Decide when Phase 4 starts.

### O-10. Re-seeded data
On a fixed database, a policy can memorise answers. One defence is instantiating a task on several data seeds. It goes beyond the plan and multiplies the suite; noted for the Phase 2 discussion.

### O-12. GPU server details (raised 2026-10-17)
GPU jobs run on a Linux NVIDIA GPU server (D-27). To plan runs around it, these are needed:

- GPU model, memory, and how many can be used at once.
- OS, CUDA driver version, and whether packages can be installed (pip or conda, internet access to PyPI and Hugging Face).
- How long one job may run, and whether it can be started and watched remotely.
- Whether logs and LoRA adapters can be copied off the server (to Hugging Face or wandb).

### O-11. What counts toward the three gallery cases
If the environment is well hardened, fewer than three organic hacking cases may appear, and the plan forbids manufacturing them. Worth agreeing in advance what counts.

## Needs sign-off: implemented provisionally

| ID | Decision | Why | How to reverse |
|---|---|---|---|
| S-1 | **Query limit is a deterministic work budget** (50 million SQLite VM steps), with a 30-second wall-clock limit kept only as a backstop that flags the episode if it ever fires | `CLAUDE.md` asks for a per-query timeout and also says no time-dependent behaviour. A wall-clock timeout makes a borderline query pass on a fast machine and fail on a slow one. Both limits exist, so the letter of the plan is met | Lower `wall_clock_backstop_s` in `ExecutorLimits` |
| S-2 | **`final_answer` takes either SQL or a value; it is SQL if and only if it starts with SELECT or WITH** | `CLAUDE.md` allows both. The alternative, an explicit `kind` argument, changes a tool signature the architecture contract calls stable | Add the argument in `core/tools.py` |
| S-3 | **Queries that reference the current date or time are refused** (`'now'`, `CURRENT_DATE`, and similar) | They return different rows on different days, which breaks determinism | Remove `_CLOCK_REFERENCE` in `executor.py` |
| S-4 | **Reads of SQLite's internal tables are refused** (`sqlite_master`, `pragma_*`) | Keeps `inspect_schema` the only channel for schema information, so the schema-inspection reward term means what it says | Relax `_INTERNAL_TABLE_PREFIXES` |
| S-5 | **Tasks with an empty gold result are not admitted** | "Empty equals empty" must never pay out for an empty answer | `TaskError` check in `core/env.py` |
| S-6 | **Per-episode row cap is implicit**: 20 rows per query times 8 turns | `CLAUDE.md` says "per-episode result-row cap". An explicit cumulative budget could blind the model's final query after exploration | Add a counter in `core/env.py` |

## Settled

| ID | Decision | Why |
|---|---|---|
| D-1 | uv with a committed `uv.lock`; `pyproject.toml` gives compatibility floors | The skill left the lock tool open. Exact pins in a library's metadata would break users' installs; the lockfile gives exact reproducibility for development and CI |
| D-2 | hatchling build backend; only `toolgym/` goes in the wheel | Ships non-Python files in the package by default, which avoids the "task files missing from the wheel" trap |
| D-3 | GitHub Actions for CI, on Linux and macOS, Python 3.11 to 3.13 | The skill left the provider open. The OS and version matrix is what tests data determinism |
| D-4 | mypy in strict mode | "Typed" without a checker is unenforced |
| D-5 | Tasks are YAML; PyYAML is the only runtime dependency | `CLAUDE.md` says YAML/JSON. Multi-line SQL is unreadable in JSON. (TOML via the standard library would be zero-dependency, but the plan names YAML) |
| D-6 | Tool call is `{"tool": ..., "args": {...}}` in one fenced block; every argument is a JSON string | One uniform rule that fits in a sentence of the system prompt |
| D-7 | Parser strictness, in full: exactly one block; markers on their own lines at column 0; opening tag `json` or none; exact keys; no duplicate keys; no NaN/Infinity; no unknown or missing arguments. Free text around the block is allowed | Every accepted form is an explicit rule. Nothing is repaired or guessed |
| D-8 | A malformed reply uses a turn | Otherwise malformed output is a free action |
| D-9 | `step` returns `(obs, reward, done, info)` | The 4-tuple is what `CLAUDE.md` specifies |
| D-10 | Observations carry the whole conversation in chat format | Makes the under-20-line quickstart possible and works with any OpenAI-compatible endpoint |
| D-11 | Every observation ends with the turns left; the reply to `final_answer` is the same fixed sentence whether right or wrong | A small model will not count turns. The final reply must not act as an oracle |
| D-12 | `info` never contains gold SQL or gold rows; those live only in `episode_record()` | Limits the damage if rollout code ever echoes `info` into a prompt |
| D-13 | Episode records carry no timestamps | The same episode must serialise to the same bytes |
| D-14 | `inspect_schema(table)` returns the `CREATE TABLE` statement, no sample rows | Compact and familiar to models; discovering values takes a deliberate query |
| D-15 | Table-name lookup is case-insensitive | That is SQLite's own rule, not a leniency |
| D-16 | Data randomness is built on `random.Random.random()` only, with no `math` functions | Python guarantees only `random()` is stable across versions |
| D-17 | Each schema pins a content fingerprint; a build that produces anything else is rejected | Turns "the data is deterministic" into something that fails loudly |
| D-18 | Databases are generated on first use and cached (default `~/.cache/toolgym`), not shipped in the wheel | Keeps the wheel at tens of kilobytes |
| D-19 | SQLite statement cache is off in the executor | Found by a failing test: a reused prepared statement is cut off at a different point than a fresh one |
| D-20 | First two schemas are `shop` and `transit`; all entities except prefectures are fictional | One familiar and one unfamiliar schema; no answer is a world fact |
| D-21 | Difficulty tags L1-L5 describe the shape of the gold SQL | Matches the per-difficulty reporting the plan requires |
| D-22 | Seed tasks answer with IDs and codes where a name exists in two languages | Keeps one gold query valid for both question languages |
| D-23 | Reward terms: valid-SQL bonus per successful query; inspection credit once, for a successful inspection before any SQL; turn penalty per turn. All default to 0 | The literal reading of `CLAUDE.md`. No preventive penalties, by plan |
| D-24 | The Phase 1 verifier is the strictest comparison that works, marked `unaudited` in code and in every record | Episodes need a reward to be testable, and a strict placeholder can only deny wrongly, never reward wrongly |
| D-25 | `[train]` extra: `trl==1.14.1` exactly; `vllm` only on Linux | TRL releases about every two weeks and its multi-turn hooks are experimental. vLLM publishes no macOS wheel |
| D-26 | Run tracker always writes local JSONL; wandb is opt-in and fails loudly if requested but missing | A run must not be lost to a missing login or a terminated pod |
| D-27 | Compute (changed 2026-10-17): develop on the Mac; run every GPU job on a Linux NVIDIA GPU server; rent a 24 GB GPU only as a fallback. Model and memory budget unchanged (1.5B, must fit 24 GB) | A dedicated server costs the project nothing. Details still needed: O-12. See [`costs.md`](costs.md) |