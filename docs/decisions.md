# Decision log

Every design decision, why it was made, and whether it is settled. Three kinds of status:

- **Settled**: inside what `CLAUDE.md` and `plan.md` allow; made and implemented.
- **Needs sign-off**: goes beyond or reinterprets the plan. Implemented provisionally where work could not proceed without it; reversible until env v0.1 is frozen.
- **Open**: not decided; the owner chooses.

Nothing is frozen until the end of Phase 2. Any item here can still be changed cheaply.

## Open: needs the owner

### O-3. Task sources and licence
Spider and BIRD are both CC BY-SA 4.0 (BIRD's databases carry mixed licences including GPL). Adapted questions, including Japanese translations, cannot be relicensed Apache or MIT. `CLAUDE.md` lists "adapted Spider/BIRD subsets (license-check)" as one source.

Recommendation: use Spider and BIRD for question patterns only; write and synthesise every task ourselves on our own schemas. Then the wheel has one licence. The package licence itself (Apache-2.0 or MIT) is also undecided; no `LICENSE` file exists yet.

### O-5. Held-out schema and held-out size
The fully held-out schema should be chosen before it is used for anything, including few-shot examples. Proposed: `hotel`. Separately, at a 45% success rate a single measured rate has a 95% interval of about ±13 points with 60 tasks, ±10 with 100, ±8 with 150. A suite near the top of the 300-500 band with 150+ held-out tasks, plus paired per-task comparison, is what makes a realistic gain detectable.

### O-6. `inspect_schema()` with no argument
Currently returns table names only (the narrowest reading of "schema detail for a table (or listing)"). That forces one call per table, so a four-table task spends half its eight turns inspecting. Alternative: one line per table listing column names, no types. Reset would still give names only.

### O-7. Extra task fields
The documented task record is `{question_en, question_ja, schema_id, gold_sql, difficulty_tag}`. Implemented exactly that plus `id`. Proposed additions: `grounding` (does the task need the schema read, or a data probe), `trap_tags`, `template_id`. Also proposed: optional per-language gold SQL, for tasks whose natural answer is a name that exists in both languages (worked around in the seed tasks by asking for IDs and codes).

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

## Decided on 2026-10-22

O-1 (verifier rules), O-2 (tool-call format vs the trainer), O-8 (pilot run) and O-9
(KL penalty) were decided when the night's build plan was approved. They are now D-28,
D-33, the Mac baseline run in [`runs.md`](runs.md), and D-35.

## Settled

| ID | Decision | Why |
|---|---|---|
| D-1 | uv with a committed `uv.lock`; `pyproject.toml` gives compatibility floors | The skill left the lock tool open. Exact pins in a library's metadata would break users' installs; the lockfile gives exact reproducibility for development and CI |
| D-2 | hatchling build backend; only `toolwright_rl/` goes in the wheel | Ships non-Python files in the package by default, which avoids the "task files missing from the wheel" trap |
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
| D-18 | Databases are generated on first use and cached (default `~/.cache/toolwright`), not shipped in the wheel | Keeps the wheel at tens of kilobytes |
| D-19 | SQLite statement cache is off in the executor | Found by a failing test: a reused prepared statement is cut off at a different point than a fresh one |
| D-20 | First two schemas are `shop` and `transit`; all entities except prefectures are fictional | One familiar and one unfamiliar schema; no answer is a world fact |
| D-21 | Difficulty tags L1-L5 describe the shape of the gold SQL | Matches the per-difficulty reporting the plan requires |
| D-22 | Seed tasks answer with IDs and codes where a name exists in two languages | Keeps one gold query valid for both question languages |
| D-23 | Reward terms (changed 2026-10-22, see D-31): valid-SQL bonus once per episode; inspection credit once, for a successful inspection before any SQL; turn penalty per turn used, charged only on success. All default to 0 | Originally the literal reading of `CLAUDE.md`. Changed in response to hacks the adversarial tests demonstrated, not preventively |
| D-24 | The Phase 1 verifier is the strictest comparison that works, marked `unaudited` in code and in every record (superseded 2026-10-22 by D-28) | Episodes need a reward to be testable, and a strict placeholder can only deny wrongly, never reward wrongly |
| D-25 | `[train]` extra: `trl==1.14.1` exactly plus torch, transformers, accelerate, peft, datasets, wandb, all installable on a Mac. `vllm` moved to a separate `[gpu]` extra, Linux only (2026-10-22) | TRL releases about every two weeks and its rollout hook is experimental. vLLM publishes no macOS wheel, and nothing on the Mac path may require a CUDA-only package |
| D-26 | Run tracker always writes local JSONL; wandb is opt-in and fails loudly if requested but missing | A run must not be lost to a missing login or a terminated pod |
| D-27 | Compute (changed 2026-10-17): develop on the Mac; run every GPU job on a Linux NVIDIA GPU server; rent a 24 GB GPU only as a fallback. Model and memory budget unchanged (1.5B, must fit 24 GB) | A dedicated server costs the project nothing. Details still needed: O-12. See [`costs.md`](costs.md) |
| D-28 | **Verifier 0.2.0** (decision O-1, approved 2026-10-22): the rule table of `research/design-brainstorm.md` section 5, written up in [`verifier_rules.md`](verifier_rules.md). One comparator for both answer kinds; value answers parsed strictly (JSON, or one text cell); every tolerance is driven by the gold cell; no substring, unit stripping or superset matching. Still `unaudited` | Every tolerance widens what counts as correct, so each is a written, tested rule. Rejected: a separate fuzzy path for value answers (two audit surfaces); an explicit answer `kind` argument (changes a stable tool signature, S-2 stands) |
| D-29 | **Predicate-drop lint** on every gold query; seven dead filters fixed by rewriting six tasks (2026-10-22) | A filter that changes nothing lets a model ignore part of the question and still be rewarded. See [`reward_hacking_gallery.md`](reward_hacking_gallery.md) case 0 |
| D-30 | **Split `v0.1-dev`**: by task ID (languages together), stratified by schema and difficulty, seed 20261022, 40% eval (30 train, 20 eval). Eval-set SHA-256 recorded in the manifest and pinned in a test | A development freeze. Too small for reported numbers; the 300+ suite gets a new version. Rejected: splitting per (task, language) row, which puts translations of eval questions into training |
| D-31 | **Reward fixes from the adversarial tests**: valid-SQL bonus once per episode; turn penalty on success only; `RewardConfig.check_success_dominates` refuses configs where a failure could score as much as a success | Each in response to a demonstrated hack (gallery cases 2-4). Rejected for the turn penalty: dropping it (the plan asks for efficiency pressure), and scaling it by outcome probability (not knowable per episode) |
| D-32 | **Known vulnerability KV-1 left open**: 9 tasks have small-integer answers a constant guess can hit. Guarded (the set cannot grow), monitored (`suspected_guess` flag in every baseline and training episode), fix deferred to the 300+ suite | The fix is rewriting 18% of the suite, which belongs with the suite's growth and its new freeze |
| D-33 | **Training uses TRL's `rollout_func`** (decision O-2, approved 2026-10-22): the episode loop runs in `training/rollout.py`; TRL receives prompt and completion token IDs, sampling log-probabilities, and an `env_mask` that is 1 only on tokens the model sampled | Keeps the strict fenced-JSON contract and the malformed-call-is-an-error behaviour. Rejected: TRL's native tool loop (`environment_factory`), which ends episodes silently on malformed calls and uses Qwen's native tool format |
| D-34 | **Rollouts use transformers `generate`, on the Mac and the GPU alike.** No vLLM backend yet | One generation path, tested on the Mac. vLLM would be faster but cannot be run or tested here |
| D-35 | **KL penalty on: `beta 0.04`** (decision O-9, approved 2026-10-22); other GRPO settings at TRL 1.14.1 defaults (`loss_type dapo`, `scale_rewards group`, `epsilon 0.2`) except `learning_rate 1e-5` (TRL's 1e-6 is sized for full fine-tuning) | `CLAUDE.md` names a KL penalty to the reference model; with LoRA the reference is the base model with the adapter off, so it costs a forward pass and no weight memory |
| D-36 | **Training refuses an unaudited verifier** unless `--allow-unaudited-verifier`, which stamps the run `reportable: false` everywhere; the results table refuses unaudited runs unless told, then stamps itself NOT REPORTABLE | Enforces "never train against an unaudited verifier" in code rather than by memory, while still allowing smoke tests |
| D-37 | **Prompted baseline**: the environment's system prompt plus two worked example episodes (train tasks `shop-015`, `transit-018`, played live against the environment) and four reminders; greedy decoding; same turn cap | The plan's "tool docs, 2-3 few-shot episodes, self-correction, same turn cap". Self-correction is the environment returning each error with turns left. Not yet tuned: tuning happens on train tasks only, before the Phase 3 freeze |
| D-38 | **Results table method**: RL as mean ± sample std over training seeds; difference as a paired bootstrap 95% interval over tasks (both languages of a task resampled together, 10,000 resamples, fixed seed) | Seed spread alone ignores how few tasks there are; the bootstrap over tasks shows that. Rejected: a t-test over 3 seeds (too few points to say anything) |
| D-39 | **Arguments may not contain three backticks**; such a call is refused as a malformed fence (found by Hypothesis, 2026-10-22) | Loosening fence detection would widen parser leniency, a reward-hacking surface. SQL and answers never need three backticks |
| D-40 | **The project is named Toolwright** (decision O-4, 2026-12-13). The Python package is `toolwright_rl` and installs as `toolwright-rl`; the GitHub repository is `manc1811/toolwright` | The old name, ToolGym, was already used by an arXiv paper and a Hugging Face organisation (`research/training-stack.md` section 5). `toolwright` itself is taken on PyPI by an unrelated AI-tools project that also installs a `toolwright` module, so a package of that name could never be published and would overwrite the other if both were installed. `toolwright-rl` / `toolwright_rl` are free. Documents dated before 2026-12-13 use the old name |
