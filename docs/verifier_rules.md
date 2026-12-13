# Verifier rules (version 0.2.0)

These are the rules `toolwright_rl/envs/sql/verifier.py` applies to decide whether a final
answer is correct. They were approved on 2026-10-22 (decision O-1) and come from
[`research/design-brainstorm.md`](research/design-brainstorm.md) section 5.

**Status: property-tested, not hand-audited.** The verifier stays marked `unaudited`
until the 100-episode hand audit is done. Any change to these rules restarts the audit.

## How to read this

A **false reward** is a wrong answer scored right. A **false denial** is a right answer
scored wrong. False rewards are worse: the model learns to produce them. Every rule
below says which way it errs. The rule IDs appear in each episode's audit record.

## The two answer kinds

`final_answer` takes one string. If it starts with `SELECT` or `WITH` (after comments),
it is a **query**; otherwise it is a **value**.

| ID | Rule |
|---|---|
| Q1 | A query answer runs in the same read-only sandbox as `execute_sql`, and its result is compared with the gold result. |
| Q2 | A query answer that returns more than 100 rows is wrong. |
| V1 | A value answer that is valid JSON is read as JSON. Any other text is one text cell. Nothing is extracted from prose: `"500 items"` is the text `500 items`, not the number 500. |
| V2 | A JSON scalar is one cell. A flat list is one column, except that when the gold is a single row of k > 1 columns, a flat list of length k is that row. A list of lists is a table. Deeper nesting, objects, `NaN` and infinities are wrong. |
| V3 | A value answer longer than 10,000 characters, or with more than 100 rows, is wrong. |
| E1 | An empty answer is wrong. |
| E2 | A query that errors is wrong. An error never matches anything, not even an empty result. |

Both kinds then go through **one comparator**. There is no second, looser path.

## Result sets

| ID | Rule | Errs toward |
|---|---|---|
| C1 | Column count must match exactly. | Denial (a superset is not accepted) |
| C2 | Column names are ignored; columns are compared by position. | Neither |
| R1 | Without a top-level `ORDER BY` in the gold query, rows are compared as a multiset: order is free, duplicates count. | Neither |
| R2 | With a top-level `ORDER BY` in the gold query, row order must match too. | Denial |

## Cells

Every cell rule is driven by the **gold** cell, never by the answer. This means the
comparator is not symmetric, on purpose.

| ID | Rule | Example match | Example mismatch |
|---|---|---|---|
| U1 | NULL equals only NULL. | `null` vs NULL | `0`, `""`, `"NULL"` vs NULL |
| B1 | Booleans are never numbers. | `true` vs `true` | `true` vs 1 |
| N1 | Integers and finite floats are numbers. | | |
| N2 | Text in plain decimal form (no leading zeros, no exponent, no separators, no units) is a number. | `"500"` vs 500 | `"0500"`, `"12,345"`, `"25%"` vs 500 / 12345 / 25 |
| N3 | Numbers compare exactly when the gold is not a float. Large integers never go through a float. | `500.0` vs 500 | `4013.0000001` vs 4013 |
| F1 | When the gold cell is a float, the answer may differ by a relative or absolute 1e-9. | `0.3` vs `0.1+0.2` | `1.6` vs 1.5 |
| T1 | Text is compared after Unicode NFKC normalisation and trimming outer whitespace. | `ＵＳＢ` vs `USB` | |
| T2 | Nothing else is folded: no case folding, no kana folding, no removal of inner spaces, no kanji-variant folding. | | `A` vs `a`, `かたかな` vs `カタカナ`, `山田太郎` vs `山田 太郎` |
| D1 | When the gold cell is an ISO date (`YYYY-MM-DD`), these renderings are accepted: `YYYY-MM-DD`, `YYYY/M/D`, `YYYY/MM/DD`, `YYYY年M月D日`. Nothing else. | `2024/3/5` vs `2024-03-05` | `03/05/2024`, `2024-03-05 00:00:00` |

## What the comparator does not do, deliberately

- No substring matching and no "first number in the text".
- No unit stripping.
- No superset matching (extra rows or columns never pass).
- No partial credit.

Each of these would make answers easier to accept, and every one of them can be gamed by
listing candidates or padding. See [`reward_hacking_gallery.md`](reward_hacking_gallery.md).

## How the rules are tested

- One example test per rule: `tests/test_verifier.py`.
- Property tests (Hypothesis): `tests/test_verifier_properties.py`. These cover changing
  a cell, adding, removing or duplicating a row, adding a column, or swapping columns
  (each must break a match), and permuting rows, NFKC rewrites, or retyping numbers
  (each must keep one). They also check that the comparator never raises and that
  constant answers never match a non-trivial gold.
- Mutation check (2026-10-22, by hand): four deliberate bugs were injected one at a time
  (case folding, set instead of multiset, loose float tolerance, tolerance on integers).
  The suite caught each one.
