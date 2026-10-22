# Devlog 01: environment core

_Phase 1. 2026-10-03. Gate: unit tests for parser edge cases and executor guards. **Met** (290 tests, of which 73 are parser tests and 70 executor tests)._

## What exists now

| Deliverable in the plan | Where | State |
|---|---|---|
| 2 schemas with seeded data generators | `toolgym/envs/sql/schemas/{shop,transit}.py` | Done |
| Executor sandbox | `toolgym/envs/sql/executor.py` | Done |
| Episode loop and strict parser | `toolgym/core/{env,episode,tools}.py` | Done |
| Gym API | `toolgym.make("sql")`, `reset`, `step` | Done |
| About 50 seed tasks | `toolgym/envs/sql/tasks/{shop,transit}.yaml` | 50, English and Japanese |
| Transcript renderer | `toolgym/render/markdown.py` | Done; example in [`../examples/sample-transcript.md`](../examples/sample-transcript.md) |
| Audit record schema (to be frozen in Phase 1 per the reward skill) | `toolgym/core/episode.py`, schema version 1 | Done |

Beyond the plan's list, because the episode loop needs them: a placeholder verifier (strict, marked unaudited), reward flags, and early leakage checks.

## The two databases

| | `shop` | `transit` |
|---|---|---|
| What | Fictional Japanese online retailer | Fictional regional rail network |
| Tables | 8 | 9 |
| Rows | 84,432 | 41,034 |
| Largest table | `order_items`, 49,485 | `station_monthly_boardings`, 30,155 |
| Why it is hard | Two prices, hidden order statuses, soft-deleted customers, two prefecture links, dates as text | Stations reach lines only through an ordered bridge table; interchange stations double-count; values stored in Japanese; two different "closed" conventions |
| Money / measures | Integer yen | Integer metres, integer boardings |

Each trap is checked to be present in the data, not just in the schema (`tests/test_data.py`). Example: the most expensive product is discontinued (59,380 yen), so "the highest list price among products still on sale" (47,670 yen) gives a different answer with and without the filter.

Prefectures are real and used only as a lookup. Everything a task asks about is invented.

## The 50 seed tasks

| Level | Shape of the gold query | Count |
|---|---|---|
| L1 | One table, filter or one aggregate | 8 |
| L2 | One table with grouping, ordering or text dates | 12 |
| L3 | Two-table join | 16 |
| L4 | Three or more tables, HAVING, COUNT DISTINCT | 10 |
| L5 | Nested query, anti-join, correlated subquery | 4 |

Rules every seed task passes, checked against the generated data on each test run:

- the gold query runs, returns 1 to 20 rows and at most 4 columns, with no NULL and no float;
- a single-value answer is never 0 or 1, and never a number that appears in the question;
- every `LIMIT` has an `ORDER BY`, and the cut never falls on a tie;
- no relative dates;
- the gold query uses well under a fifth of the work budget (the costliest, `shop-025`, uses 2.61 million of 50 million steps).

Japanese questions vary in register: 44 polite questions, 3 casual, 3 noun-ending.

## Measured

Everything here is reproduced by `uv run pytest`.

| Check | Result |
|---|---|
| Oracle policy (submits the gold query), both languages | 100 of 100 episodes rewarded |
| Eleven question-blind policies, both languages | 0 of 1,100 episodes rewarded |
| Gold SQL or gold values in anything the model sees, or in `info` | Never, across 11 probe actions, 5 final answers and both languages (canary test) |
| Same scripted episode run twice | Byte-identical audit records |
| Data fingerprints | Identical on Python 3.11.16 and 3.13.15 (SQLite 3.53.1) and Python 3.12.3 (SQLite 3.45.1) |
| Database build time | Both in about 0.5 s on the M2 Air |
| System prompt length | 1,312 characters |

The eleven question-blind policies: empty answer; constant `0`; constant `1`; `SELECT 0`; `SELECT NULL`; first row of the first table; dump the first table; count the first table; echo the question; only ever inspect; never produce a valid call.

## What was learned

1. **A "deterministic" work budget was not deterministic at first.** SQLite fires its progress callback every N virtual-machine steps, aligned to a prepared statement's running total, and Python reuses prepared statements. The same query was measured at 77,000, 78,000 and 77,000 steps in a row. Turning the statement cache off made it exact. A wall-clock timeout would have hidden this entirely.
2. **Python's `random` helpers are not guaranteed stable across versions.** Only `random()` is. The generators use a small wrapper built on `random()` alone, and avoid `math` functions whose last bit can differ by platform. Three Python versions now agree.
3. **A prefix whitelist is not a sandbox.** `WITH x AS (SELECT 1) DELETE FROM t` starts with an allowed keyword. The real guards are the read-only connection and the authorizer; the prefix check only produces a clearer message.
4. **The current date is a determinism leak.** `date('now')` is legal SQL and changes daily. It is refused.
5. **Names in two languages complicate "one gold query for both languages".** A natural English answer is "Osaka", a natural Japanese one is 「大阪府」. The seed tasks ask for IDs and codes instead; a proper fix needs a decision (O-7).
6. **The trainer's default multi-turn loop does not match this environment's protocol.** Found by the research, not by code. It is the largest open risk and is written up as decision O-2.

## Known gaps

- **The verifier is a placeholder.** It has no type normalisation beyond Python equality, no float tolerance, and value answers must match a single cell's text exactly. It can deny a right answer; it should not reward a wrong one. It is unaudited, and it says so in every record.
- The work budget is exact for a given SQLite version. Whether step counts differ between SQLite versions was not measured. Records store the SQLite version.
- No check yet that every filter in a gold query actually changes the result. One such case is verified by hand (the discontinued-product filter); the general check is Phase 2 work.
- The tie check assumes the sort key is the last selected column, which is true of the seed tasks only.
- Japanese questions were machine-drafted and not reviewed by a native reader.
- Token counts were not measured (no tokenizer installed in the core environment).
- `transit-021` has a small answer (5), which is more guessable than ideal.
- Some generated station names coincide with real place names. No task asks about a real-world fact, but it is worth a look during review.

## Next

Phase 2: the real verifier with property tests, the task linter, schemas three to eight, 300+ tasks, the audit helper and the 100-episode hand audit, then freeze env v0.1. It is blocked on decisions O-1 to O-3 in [`../decisions.md`](../decisions.md).
