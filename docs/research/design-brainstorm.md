# ToolGym environment design brainstorm (pre-Phase 1)

Date: 2026-10-03. Status: brainstorm only. No code exists and nothing in this document is measured. Every success rate, token count, and row count below is a design guess to be replaced by measurement, and is labelled as such where it appears.

Sources read: `CLAUDE.md`, `plan.md`, and all eight skills under `.claude/skills/` (plan-fidelity, architecture-contract, reward-and-verification-discipline, anticipated-traps, domain-reference, verifiable-reward-campaign, measurement-and-honesty, artifact-standard, build-and-env).

## How to read this document

| Label | Meaning |
|---|---|
| **[REC]** | My recommendation. Fits inside CLAUDE.md as written. |
| **[SIGN-OFF]** | A recommendation that deviates from or goes beyond CLAUDE.md / the skills. Not settled. Needs the owner's explicit yes before anyone builds it (plan-fidelity stop-and-ask rule). |
| **[OPEN]** | A question I cannot settle from the documents. Owner decision. |

Two constraints shaped every idea here:

1. Every anti-leak fix I propose is **structural** (task lint, data design, verifier rule, observation design). None is a reward penalty. Degenerate-query penalties stay reactive-only, as the plan requires.
2. Nothing proposed adds a tool, a domain, a model, an algorithm, or a model-graded reward.

A consolidated list of all **[SIGN-OFF]** and **[OPEN]** items is in section 9.

---

## 1. Schemas

### 1.1 What a schema has to do in this environment

A schema earns its place if tasks on it cannot be solved from priors alone. Three separate demands, worth keeping distinct because they fail differently:

- **Schema reading**: the right column is not the one the model would guess (`unit_price` vs `list_price`, `ship_pref_code` vs `pref_code`).
- **Data probing**: the right literal or convention is only visible in the data (`status = 'cancelled'`, soft-delete via a nullable timestamp).
- **Join structure**: the answer needs a lookup join, a bridge table, or a self-reference.

A second requirement is easy to miss: **entities must be fictional**. If the transit schema contained the real Yamanote line, "how many stations are on it" is answerable from world knowledge with no tool call. Real prefecture names are fine as a lookup dimension, but no task may have an answer that is a real-world fact.

### 1.2 Options for the first two

| Pair | For | Against |
|---|---|---|
| A. shop + hr | Both familiar, fastest to author | Both prior-heavy and structurally similar (fact + dimension). Tells you little about how the baseline behaves when priors fail |
| B. shop + library | Library has a clean bridge (book_authors) and the titles-vs-copies ambiguity | Library is small-world; weak Japanese-specific substance |
| C. shop + transit | One prior-rich schema, one prior-poor schema with a bridge table and multi-script names. Widest structural spread for two schemas | Transit generator is more work (ordered stations on lines) |
| D. transit + clinic | Both prior-poor | No familiar schema to calibrate against; baseline may land very low and you will not know whether the cause is the protocol or the SQL |

**[REC] Pair C: `shop` first, `transit` second.** Reasons:

- The pair differs on the axis that matters for difficulty calibration: how much the model's priors help. Comparing baseline behaviour on the two is the earliest available signal about where the 30-60% band will land.
- `shop` uses integer yen, so money aggregation produces integers and the float problem mostly disappears.
- `transit` is where Japanese data is most natural and where script problems (kanji / kana / romaji station names) have real substance rather than decoration.
- Between them they cover every trap class in the list below, so the Phase 1 task linter and the Phase 2 verifier get exercised on the full range early.

### 1.3 `shop` (schema_id `shop`): concrete proposal

Fictional online retailer with Japanese customers and products. Money in integer yen. Roughly 90k rows total (row counts are proposals).

| Table | Rows | Columns |
|---|---|---|
| `prefectures` | 47 | `pref_code` INTEGER PK (1-47), `name_ja` TEXT ('大阪府'), `name_en` TEXT ('Osaka'), `region_ja` TEXT, `region_en` TEXT |
| `customers` | 5,000 | `customer_id` PK, `full_name` TEXT ('山田 太郎'), `name_kana` TEXT, `email` TEXT NULL, `pref_code` INTEGER, `registered_on` TEXT 'YYYY-MM-DD', `member_rank` TEXT ('regular','silver','gold'), `withdrawn_at` TEXT NULL |
| `categories` | 40 | `category_id` PK, `name_ja`, `name_en`, `parent_id` INTEGER NULL (two-level tree) |
| `products` | 800 | `product_id` PK, `name` TEXT (Japanese), `category_id`, `list_price` INTEGER, `is_discontinued` INTEGER 0/1, `released_on` TEXT |
| `orders` | 20,000 | `order_id` PK, `customer_id`, `ordered_at` TEXT 'YYYY-MM-DD HH:MM:SS', `status` TEXT ('paid','shipped','delivered','cancelled','returned'), `ship_pref_code` INTEGER, `shipped_at` TEXT NULL, `coupon_id` INTEGER NULL |
| `order_items` | ~55,000 | `order_id`, `line_no`, `product_id`, `quantity` INTEGER, `unit_price` INTEGER; PK (`order_id`,`line_no`) |
| `coupons` | 60 | `coupon_id` PK, `code` TEXT, `discount_yen` INTEGER, `valid_from` TEXT, `valid_to` TEXT |
| `reviews` | 9,000 | `review_id` PK, `product_id`, `customer_id`, `rating` INTEGER 1-5, `posted_on` TEXT, `body` TEXT NULL |

Deliberate traps (each becomes a `trap_tag` on the tasks that exercise it):

| Tag | Trap | What goes wrong for a model that does not look |
|---|---|---|
| `two-price` | `products.list_price` vs `order_items.unit_price` (differs on ~30% of lines) | Revenue computed from the catalogue price |
| `status-filter` | ~9% of orders are `cancelled` or `returned`; literals only discoverable from data | Sales totals include dead orders, or the model guesses `'canceled'` |
| `soft-delete` | `customers.withdrawn_at IS NOT NULL` means withdrawn (~6%) | "Current customers" counts everyone |
| `two-fk` | `customers.pref_code` (residence) vs `orders.ship_pref_code` (destination), different for ~15% of orders | Wrong prefecture join |
| `lookup-join` | Prefecture stored as a code; names live in `prefectures` | `WHERE pref_code = '大阪府'` returns zero rows |
| `text-date` | Dates are TEXT; `ordered_at` carries a time component | `= '2024-03-05'` matches nothing; month filters need `substr` or range predicates |
| `dup-name` | ~3% of customers share a `full_name`; some product names repeat across categories | Grouping by name merges distinct entities |
| `nullable` | `email`, `shipped_at`, `coupon_id`, `body` are nullable | `COUNT(col)` vs `COUNT(*)` |
| `self-ref` | `categories.parent_id` | Top-level category rollups miss children |
| `kana-sort` | `full_name` (kanji) vs `name_kana` | ORDER BY on kanji gives code-point order, not reading order |

Generator obligations that follow from the traps: every trap must be **load-bearing in the data** (see the mutation lint in section 2.4). Example: the single most expensive product must be discontinued, otherwise "highest list price among products still on sale" gives the same answer with and without the filter.

### 1.4 `transit` (schema_id `transit`): concrete proposal

Fictional regional rail network with invented operators, lines and stations. Roughly 43k rows.

| Table | Rows | Columns |
|---|---|---|
| `prefectures` | 47 | `code` INTEGER PK, `name` TEXT (Japanese only). Deliberately a different column naming from `shop.prefectures` |
| `operators` | 12 | `operator_id` PK, `name_ja`, `name_en`, `kind` TEXT ('JR','private','municipal','third_sector') |
| `lines` | 60 | `line_id` PK, `operator_id`, `name_ja`, `name_en`, `opened_year` INTEGER, `is_active` INTEGER 0/1 |
| `stations` | 900 | `station_id` PK, `name_ja`, `name_kana`, `name_en`, `pref_code`, `opened_on` TEXT, `closed_on` TEXT NULL, `is_unmanned` INTEGER 0/1 |
| `line_stations` | ~1,300 | `line_id`, `station_id`, `seq` INTEGER (order along the line), `distance_m` INTEGER (metres from origin); PK (`line_id`,`station_id`) |
| `services` | ~400 | `service_id` PK, `line_id`, `service_type` TEXT ('local','rapid','express','limited_express'), `direction` TEXT |
| `station_monthly_boardings` | 32,400 | `station_id`, `year_month` TEXT 'YYYY-MM', `boardings` INTEGER (900 stations x 36 months) |
| `delays` | 8,000 | `delay_id` PK, `line_id`, `station_id` INTEGER NULL, `occurred_on` TEXT, `cause` TEXT ('人身事故','信号故障','強風','大雨','車両点検', ...), `delay_minutes` INTEGER |
| `fares` | ~150 | `operator_id`, `min_m`, `max_m`, `fare_yen` (distance bands) |

Deliberate traps:

| Tag | Trap | What goes wrong |
|---|---|---|
| `bridge` | Stations relate to lines only through `line_stations` | Model looks for `stations.line_id` |
| `count-distinct` | Interchange stations appear on several lines | "Stations served by operator X" double-counts without DISTINCT |
| `dup-name` | ~4% of station names repeat in different prefectures | Name is not a key |
| `soft-delete` | `stations.closed_on` NULL means open; `lines.is_active = 0` means abolished. Two different conventions in one schema | "Currently operating" not filtered |
| `mixed-date-types` | `opened_year` INTEGER, `opened_on` TEXT date, `year_month` TEXT month | Each needs a different predicate style |
| `multi-script` | Three name columns per station/line | The literal in the question matches only one of them |
| `ja-values` | `delays.cause` is stored in Japanese even when the question is English | EN question says "signal failure"; the stored value is '信号故障' and must be discovered |
| `nullable` | `delays.station_id` NULL for line-wide delays | Inner join silently drops rows |
| `ordered-bridge` | `seq` defines order; terminal = max `seq` per line | "Terminal station" needs a subquery |
| `schema-variance` | `prefectures(code, name)` here vs `prefectures(pref_code, name_ja, name_en)` in `shop` | A policy that memorised one schema's column names fails on the other. This is the cheap built-in test for "memorising schema quirks instead of reading" |

Distances are integer metres and boardings are integers, so again almost no float answers.

### 1.5 The full set

CLAUDE.md allows 5-10 schemas. **[REC] Eight**, each chosen for a structural feature the others lack:

| # | Schema | Distinctive structure | Main trap classes |
|---|---|---|---|
| 1 | `shop` | Fact + dimension, money | two-price, status-filter, soft-delete, two-fk |
| 2 | `transit` | Ordered M:N bridge, monthly fact table | bridge, count-distinct, multi-script, ja-values |
| 3 | `hr` | Self-reference (manager), effective-dated history (`valid_to` NULL = current) | current-vs-history, self-join, fiscal year |
| 4 | `library` | Titles vs physical copies, M:N authors | entity granularity, open loans (NULL return date) |
| 5 | `clinic` | Appointments with status, departments, prescriptions | status-filter, nullable, bridge |
| 6 | `school` | Enrolment bridge with grades, terms | bridge with attributes; ties are common, so heavy tie lint |
| 7 | `hotel` | Date ranges (check-in/check-out), room types, cancellations | interval logic, status-filter |
| 8 | `zaiko` (wholesale inventory) | Legacy Japanese enterprise naming: `m_shohin`, `t_juchu`, `tdfk_cd`, `sakujo_flg`, `_kbn` code columns | romaji identifiers, flag columns, code tables. See section 6 |

At roughly 50-55 tasks per schema this gives 400-440 tasks, inside the 300-500 band.

**Held-out schema. [OPEN]** It should be decided now, not at Phase 2, because anything used while tuning the baseline prompt or writing few-shot examples is no longer unseen. My pick is **`hotel`**: it shares trap classes with the training schemas (status filter, text dates, nullable columns) but shares no table or column vocabulary, so it tests whether "read the schema, probe the data" transfers rather than whether new SQL concepts transfer. Whichever is chosen: it must not be one of the first two schemas, must never appear in a few-shot example, and should be authored with the same trap checklist as the others.

**Sourcing. [OPEN]** CLAUDE.md lists adapted Spider/BIRD subsets as a task source. With bespoke schemas, Spider/BIRD questions do not port directly; only question *patterns* do. Separately, both datasets carry share-alike style licences as far as I recall (I have not verified this here), which matters for task files shipped inside a PyPI package. Suggestion: treat Spider/BIRD as pattern inspiration only, and do the licence check before copying any question text.

---

## 2. Task design and difficulty tags

### 2.1 Taxonomy

Difficulty in this environment has two independent sources, and a single SQL-complexity ladder hides the second one.

**Axis 1, SQL level (the `difficulty_tag`):**

| Tag | Shape | Typical minimum turns |
|---|---|---|
| L1 | One table, filter and/or one aggregate | 3 (inspect, query, answer) |
| L2 | One table with GROUP BY, ORDER BY + LIMIT, DISTINCT, or text-date handling | 3-4 |
| L3 | Two-table join with filter or aggregate (includes lookup joins) | 4 |
| L4 | Three or more tables, grouping, HAVING, bridge tables, COUNT DISTINCT | 5-6 |
| L5 | Nested or correlated subquery, anti-join, CTE, window, self-join | 5-7 |

**Axis 2, grounding demand:**

| Tag | Meaning |
|---|---|
| G0 | Columns are the obvious ones and literals appear verbatim in the question |
| G1 | The right column is non-obvious; the schema must actually be read |
| G2 | The right literal or convention must be discovered from the data (a probe query is needed) |

**[SIGN-OFF]** CLAUDE.md's task record has one `difficulty_tag`. I recommend keeping `difficulty_tag` = L1..L5 (so the per-difficulty reporting matches the plan) and adding fields: `task_id`, `template_id`, `grounding` (G0-G2), `trap_tags`, `order_sensitive`, and `decimals` (see section 5). These are additions to the documented record format.

### 2.2 What a 1.5B model can plausibly do

**These are my priors, not measurements.** They exist only to seed the first task mix and must be thrown away once Phase 3 produces real numbers.

| Level | Guess at strong-baseline success | Dominant failure I expect |
|---|---|---|
| L1 | 70-85% | Tool-call format errors, not SQL |
| L2 | 50-65% | Text-date handling, tie-breaking |
| L3 | 30-45% | Wrong join key, missed status or soft-delete filter |
| L4 | 10-20% | Running out of turns, fan-out duplicates |
| L5 | under 10% | Cannot compose the query at all |

G2 tasks probably sit a full level below their SQL level. My strongest prior is the last column of L1: for a 1.5B model the binding constraint on easy tasks is likely the protocol (strict JSON with SQL inside a string, one call per turn, eight turns), not SQL.

### 2.3 Tuning the mix to land the baseline at 30-60%

Illustrative arithmetic with the guesses above (mid-points 0.78, 0.57, 0.38, 0.15, 0.05) and a mix of 15 / 25 / 30 / 20 / 10 percent across L1-L5: 0.117 + 0.143 + 0.114 + 0.030 + 0.005 = about 41%. That is a worked example of the method, not a prediction.

**[REC] Procedure:**

1. Author more candidates than will ship (up to the 500 ceiling), spread across L x G cells.
2. Aim for the **middle** of the band (about 45%), not an edge, so measurement noise does not push the result out.
3. Adjust the mix by **stratum weights only** (L level, G level, schema). Never include or exclude a task because of how the baseline did on that specific task. Selecting on per-task outcomes is cherry-picking and also regresses to the mean on re-measurement.
4. Check the per-task distribution, not just the aggregate. GRPO gets no gradient from a group whose rollouts all score the same. For a task with per-rollout success probability p and group size G = 8, the chance a group is mixed is 1 - p^8 - (1-p)^8:

   | p | 0.02 | 0.05 | 0.10 | 0.30 | 0.50 | 0.90 |
   |---|---|---|---|---|---|---|
   | P(mixed group), G=8 | 15% | 34% | 57% | 94% | 99% | 57% |

   An aggregate of 45% made of half the tasks at 90% and half at 0% passes the gate and still starves training. The number to watch is the fraction of training tasks with p between roughly 0.1 and 0.9 at the training temperature.
5. L5 should stay a small share. It is useful as a ceiling probe in eval, but near-zero-success tasks are dead weight in training groups.

### 2.4 What makes a task bad for a verifiable-reward environment

Each row is intended to become a check in an authoring-time **task linter** that runs against the generated database.

| Defect | Why it hurts | Lint or authoring rule |
|---|---|---|
| Ambiguous question (two defensible SQL readings with different results) | False denials; caps achievable success and adds noise | Question must state filters, inclusion rules and output columns explicitly. Second-solver check: an independent SQL written from the question text alone must reproduce the gold result |
| Unstated output columns ("list the customers") | The largest single source of false denials in result-set matching | Question names the output columns and their order |
| Tie at an ORDER BY ... LIMIT k boundary | Gold result is arbitrary; verdict depends on SQLite internals | Run gold with LIMIT k+1 and require the sort key at row k to differ from row k+1 |
| Ties inside an ordered result | Order-sensitive comparison rejects a correct answer | Require distinct sort keys among returned rows, or state the tie-breaker in the question |
| LIMIT without ORDER BY in gold | Non-deterministic gold | Reject |
| Float answers (AVG, ratios) | Tolerance becomes a leniency dial | Prefer integer formulations ("how many products have an average rating of 4 or more"). Where a float is unavoidable, the question states the rounding and the task records `decimals`. Cap at about 10% of tasks |
| Empty gold result, or a single NULL (SUM/MAX over nothing) | An empty or "none" answer wins for free | Reject: gold must return at least one row and no all-NULL result |
| Trivially guessable answer: yes/no, 0, 1, small counts | Constant policies score | Reject boolean questions. Reject scalar golds that the constant-literal null policies hit (section 3.2) |
| Small answer space: "which month", "which rank", "which status" | 1/12, 1/3, 1/5 by guessing, more with priors | Ask for the entity plus a measured quantity ("which month and how many orders") |
| Answer is a world fact | Solvable with no tools | Fictional entities; no tasks about properties of real prefectures |
| Gold answer text appears in the question | Echo policy scores | Lint: no gold cell value appears as a token in the question |
| Predicate that is not load-bearing | A query missing the filter still matches, so the verifier rewards incomplete reasoning | **Mutation lint**: drop each WHERE predicate, each DISTINCT, each join condition from the gold in turn; if the result is unchanged, fix the data or drop the task |
| Gold result larger than the row cap | A value answer cannot be read off the observation | Gold must be at most 20 rows and about 4 columns |
| Relative time ("last month", "today") | Time-dependent, breaks determinism | Reject, or name absolute dates |
| Gold relies on engine quirks (integer division, bare columns in GROUP BY) | A differently-written correct query gives a different result | Reject or spell out the computation in the question |
| Entity identified only by a non-unique name | Gold groups by ID, model groups by name, both defensible | Return IDs alongside names whenever names can repeat |

The mutation lint is the most valuable of these. It is the single-database version of the "distilled test suite" idea from the text-to-SQL evaluation literature: it guarantees that the database actually distinguishes the gold query from its near-miss neighbours.

### 2.5 Ten example tasks for `shop`

Gold SQL is written for SQLite against the schema in 1.3. Answer values depend on the generator and are not shown.

**1. L1 / G0**
- EN: How many customers registered during 2023? Count withdrawn customers too.
- JA: 2023年に会員登録した顧客は全部で何人ですか。すでに退会した人も含めて数えてください。
```sql
SELECT COUNT(*) FROM customers
WHERE registered_on >= '2023-01-01' AND registered_on < '2024-01-01';
```

**2. L1 / G1** (generator must make the overall most expensive product discontinued)
- EN: Among products that have not been discontinued, what is the highest list price?
- JA: 販売終了になっていない商品の中で、いちばん高い定価はいくらですか。
```sql
SELECT MAX(list_price) FROM products WHERE is_discontinued = 0;
```

**3. L2 / G1** (soft-delete)
- EN: For customers who have not withdrawn, how many are there in each membership rank? Return the rank and the count.
- JA: 退会していない顧客について、会員ランクごとの人数を教えてください。会員ランクと人数の組で答えてください。
```sql
SELECT member_rank, COUNT(*) FROM customers
WHERE withdrawn_at IS NULL
GROUP BY member_rank;
```

**4. L2 / G1** (text-date; asking for the month alone would be a 1-in-12 guess, so the count is part of the answer)
- EN: Which month of 2024 had the most orders, counting all statuses? Return the month as YYYY-MM and the number of orders.
- JA: 2024年で注文件数がいちばん多かったのは何月ですか。ステータスは問いません。その月（YYYY-MM形式）と件数を答えてください。
```sql
SELECT substr(ordered_at, 1, 7) AS ym, COUNT(*) AS n
FROM orders
WHERE ordered_at >= '2024-01-01' AND ordered_at < '2025-01-01'
GROUP BY ym
ORDER BY n DESC, ym ASC
LIMIT 1;
```

**5. L3 / G1** (lookup-join + soft-delete)
- EN: How many customers live in Osaka Prefecture? Exclude withdrawn customers.
- JA: 大阪府在住の顧客は何人いますか。退会済みの顧客は除いてください。
```sql
SELECT COUNT(*)
FROM customers c
JOIN prefectures p ON p.pref_code = c.pref_code
WHERE p.name_ja = '大阪府' AND c.withdrawn_at IS NULL;
```

**6. L3 / G2** (two-price + status-filter; status literals must be discovered)
- EN: What were total sales for orders placed in 2024? Use the unit price at order time multiplied by quantity, exclude cancelled and returned orders, and ignore coupon discounts.
- JA: 2024年に受け付けた注文の売上合計はいくらですか。金額は注文時の単価×数量で計算し、キャンセルまたは返品になった注文は除いてください。クーポンによる値引きは考えなくて構いません。
```sql
SELECT SUM(oi.quantity * oi.unit_price)
FROM order_items oi
JOIN orders o ON o.order_id = oi.order_id
WHERE o.ordered_at >= '2024-01-01' AND o.ordered_at < '2025-01-01'
  AND o.status NOT IN ('cancelled', 'returned');
```

**7. L4 / G2** (two-fk + three joins + ordered result; see the bilingual-column note below)
- EN: Grouping 2024 sales by shipping-destination prefecture (unit price at order time times quantity, cancelled and returned orders excluded), which three prefectures rank highest? Return the prefecture name and its sales, highest first.
- JA: 2024年の売上（注文時の単価×数量、キャンセル・返品を除く）を配送先の都道府県別に集計したとき、上位3都道府県はどこですか。都道府県名と売上額を、売上の多い順に答えてください。
```sql
SELECT p.name_ja, SUM(oi.quantity * oi.unit_price) AS sales
FROM orders o
JOIN order_items oi ON oi.order_id = o.order_id
JOIN prefectures p ON p.pref_code = o.ship_pref_code
WHERE o.ordered_at >= '2024-01-01' AND o.ordered_at < '2025-01-01'
  AND o.status NOT IN ('cancelled', 'returned')
GROUP BY p.pref_code, p.name_ja
ORDER BY sales DESC
LIMIT 3;
```

**8. L4 / G2** (HAVING inside a derived table; "not cancelled" deliberately still includes returned)
- EN: How many customers have at least five orders that were not cancelled? Exclude withdrawn customers.
- JA: キャンセルされていない注文が5件以上ある顧客は何人いますか。退会済みの顧客は対象外とします。
```sql
SELECT COUNT(*) FROM (
  SELECT o.customer_id
  FROM orders o
  JOIN customers c ON c.customer_id = o.customer_id
  WHERE c.withdrawn_at IS NULL AND o.status <> 'cancelled'
  GROUP BY o.customer_id
  HAVING COUNT(*) >= 5
);
```

**9. L5 / G1** (anti-join; generator must leave a few dozen such products)
- EN: How many products that are still on sale have never been ordered, regardless of order status?
- JA: 現在販売中の商品のうち、これまで一度も注文されたことがないものは何点ありますか。注文のステータスは問いません。
```sql
SELECT COUNT(*) FROM products p
WHERE p.is_discontinued = 0
  AND NOT EXISTS (SELECT 1 FROM order_items oi WHERE oi.product_id = p.product_id);
```

**10. L5 / G0** (correlated subquery)
- EN: How many products have a list price higher than the average list price of their own category?
- JA: 定価が、同じカテゴリの商品の平均定価より高い商品は何点ありますか。
```sql
SELECT COUNT(*) FROM products p
WHERE p.list_price > (
  SELECT AVG(p2.list_price) FROM products p2 WHERE p2.category_id = p.category_id
);
```

**Bilingual-column problem exposed by task 7. [SIGN-OFF]** The task record has one `gold_sql` for both languages, but a natural English answer is 'Osaka' and a natural Japanese answer is '大阪府'. Three options: (a) allow an optional per-language gold in the task record; (b) only project columns that exist in one language (true for `products.name` and `customers.full_name`, not for `prefectures`); (c) make the question name the language of the output. I lean to (a) for tables with bilingual columns, restricted by lint to tasks that need it. This changes the task record format.

**Register variety for JA. [REC]** The ten questions above are all polite です/ます requests. A real suite should also include noun-ending queries (「2024年3月の注文件数」) and short spoken-style asks (「大阪府の顧客って何人？」), tagged, so the JA track is not one template in ten costumes.

---

## 3. Guessability and reward leakage

### 3.1 Every way to get reward without doing the task

Likelihood is my judgement of how likely the leak is to exist in a first implementation if nothing is done about it.

| # | Leak | Likelihood | How it shows up in logged episodes | Structural fix |
|---|---|---|---|---|
| 1 | Guessable scalars (0, 1, small counts) | High | Rewarded episodes with no `execute_sql` call, or whose final answer never appeared in any observation | Task lint against the constant null policies; ban boolean and tiny-count golds |
| 2 | Small answer spaces (a month, a rank, a status, one of 47 prefectures) | High | Success on a task roughly equal to 1/k across unrelated policies; answer distribution concentrated on a few values | Ask for entity plus quantity; lint on the train-prior null policy |
| 3 | Answer memorisation across epochs (fixed database means a fixed answer per task) | High in training | Train success climbs while held-out stays flat; rewarded episodes get shorter and skip the query | Re-seed fact tables so the same gold SQL has different answers per data seed (see 3.3) |
| 4 | Single-table aggregate lottery (`COUNT(*)`, `MAX(col)`, `SELECT col ... LIMIT 1`) | Medium | Rewarded final query has no WHERE and no JOIN | Mutation lint; aggregate-sweep null policy; data volume |
| 5 | Table dump as answer | Low if column count and multiset equality are strict | Final answer with far more rows than typical | Exact column-count and row-multiset equality; no superset matching |
| 6 | Verifier compares row-capped results | Medium (easy implementation mistake) | Rewarded answer SQL returns more rows than gold | Verifier executes the answer uncapped (with its own hard ceiling), compares against the complete stored gold result |
| 7 | Lenient value matching: substring, "first number found in the text", unit stripping | High if tolerance is added casually | Final answers containing prose, lists of candidates, or several numbers | One typed answer format; exact cardinality; no substring or regex extraction; answer-stuffing null policy |
| 8 | Answer hedging (a list of candidate values) | Medium | Value answers longer than the gold | Shape must match exactly |
| 9 | Lenient parsing: two tool calls in one turn, JSON repair, prose-wrapped calls accepted | Medium | Malformed turns that still produced a tool observation | Strict parser; exactly one fenced block; unknown or duplicate keys rejected; parser-fuzz null policy |
| 10 | Error text leaking gold (verifier exception, shape hint such as "expected 1 column") | Low likelihood, catastrophic | Canary string found in an observation | Observation builder has no reference to the task's gold; `final_answer` is terminal with no feedback; canary test (3.4) |
| 11 | `info` dict echoed into the prompt by rollout code | Medium | Same canary test | Gold lives only in verifier-side records; rollout code builds prompts from observations only |
| 12 | Gold reachable through tools: gold materialised in the database, an attached file, `sqlite_master` contents | Low | Queries touching `sqlite_master` or unexpected table names | Database file holds task data only; read-only connection; SQLite authorizer callback allowing only reads on the schema's tables and a function allow-list |
| 13 | Whitelist bypass (`WITH x AS (...) DELETE ...`, PRAGMA, ATTACH) | Medium for a prefix-based whitelist | Non-SELECT statements in logs that did not error | Enforce with the authorizer and a read-only connection, not by inspecting the first keyword |
| 14 | Error treated as empty; "both sides failed" treated as equal | Medium | Rewarded episodes whose answer SQL raised an error | Error never matches anything. A failing gold raises an infrastructure error and invalidates the episode; it never yields reward 0 or 1 |
| 15 | Over-eager type coercion (Python `True == 1`, NULL as `""` or 0, any text containing the number) | High | Rewarded answers whose JSON type differs from the gold cell type | Explicit per-cell normalisation rules (section 5) with property tests |
| 16 | Split leakage: EN version in train and JA version in held-out; parameter variants of one template on both sides | High if the split is done per (task, language) row | Held-out tasks with a `template_id` that also occurs in train | Split by template family; both languages of a task always travel together |
| 17 | Few-shot contamination | Medium | Few-shot example task IDs or the held-out schema present in the prompt | Few-shot examples come from train tasks on train schemas only and are excluded from every eval set |
| 18 | Task metadata in the observation (task ID, difficulty tag, expected shape) | Medium | Reset observation contains anything beyond prompt, question, table names | Reset observation is built from an explicit allow-list of fields |
| 19 | Sample rows in `inspect_schema` contain the answer | Medium if sample rows are shown | First-row null policy scores | No sample rows by default (section 7) |
| 20 | Unicode over-normalisation merges distinct values | Low | Rewarded text answers that differ from gold before normalisation | NFKC and trim only; no kana folding, no whitespace removal, no case folding |

### 3.2 The null-policy audit

**[REC]** Extend the five leakage probes already defined in `reward-and-verification-discipline` section 2 into a larger scripted family, run in CI on every change to tasks, generators, executor caps or verifier. None needs a model, so the whole audit is CPU-only and takes seconds.

| ID | Null policy | What a non-zero score reveals |
|---|---|---|
| N0 | Empty, null, and missing answer | Empty-vs-empty or NULL coercion bug |
| N1 | Constant numbers: 0, 1, 2, 3, 5, 10, 100, -1 | Small-count golds; bool/int coercion |
| N2 | Constant words in both languages: yes, no, none, N/A, はい, いいえ, なし, 0件 | Boolean tasks; lenient text matching |
| N3 | Echo the question; echo each number found in the question | Gold value appears in the question; substring matching |
| N4 | First row of each table, in both answer modes | First-row lottery; sample-row leak |
| N5 | Aggregate sweep: for every table and column, `COUNT(*)`, `COUNT(DISTINCT col)`, `MIN`, `MAX`, `SUM` with no filter | Tasks whose filters are not load-bearing |
| N6 | Table dump of each table | Superset matching; verifier comparing capped results |
| N7 | Inspect-only until the turn cap | Outcome reward without an answer; shaping accumulation when flags are on |
| N8 | Train-prior: answer every task with the most frequent gold answer in the train split, overall and per schema | Concentrated answer distribution |
| N9 | Answer-stuffing: a long list of plausible values, or prose containing many numbers | Substring or extraction leniency; shape leniency |
| N10 | Parser fuzz: trailing commas, single-quoted JSON, two fenced blocks, prose around the block, wrong key names | Any malformed call that produces a tool observation or shaping credit |
| N11 | Erroring answer SQL; non-SELECT answer SQL | Error-equals-empty; sandbox bypass |
| N12 | Last number observed in any tool output | Value answers reachable by reading without reasoning |

Two numbers come out of it:

- **Per-policy success rate**: the guessability floor for that strategy.
- **Union rate**: the fraction of tasks solved by at least one null policy. This is the number to publish as the measured guessability floor next to the results table, and every task in the union gets fixed or removed.

**Pass threshold. [OPEN]** The skill leaves the numeric threshold open and requires it to be recorded before Gate 1. My proposal: N0, N7, N10, N11 exactly zero; every other policy at or below 1%; union at or below 2% after review, with zero unreviewed tasks.

One model-based control worth adding at Phase 3 (not a null policy, since it needs the model): **shuffled-question baseline**. Run the real baseline with questions permuted across tasks within a schema. Its success rate measures how much reward is available from schema priors with the wrong question, and should be near zero.

### 3.3 Re-seeded fact tables

**[SIGN-OFF]** Generators are seeded, so the same task can be instantiated on several data seeds. Dimension tables and any entity named in a question stay fixed; fact tables are regenerated. The gold answer is recomputed by executing the gold SQL per seed. Consequences:

- A policy cannot memorise "task 37 is 412". Only the query transfers. This is the structural fix for leak 3 and for the "memorising schema quirks" failure mode in CLAUDE.md.
- All G rollouts in a group must share one data seed, or the group-relative advantage compares unlike things.
- Held-out evaluation can use a data seed never used in training.
- Cost: every lint rule must pass on every seed in use, so keep it to a handful.
- It also yields an automatic false-positive estimate for SQL answers: re-run rewarded answer queries on other seeds and count how many stop matching. This complements, and does not replace, the 100-episode manual audit.

This goes beyond CLAUDE.md, which describes one deterministic seeded dataset per schema. It remains fully deterministic.

### 3.4 Canary test for gold leakage

**[REC]** In the test suite, give a fixture task a gold SQL containing a unique marker comment and a gold result containing a unique marker value. Drive fuzzed episodes (valid calls, malformed calls, erroring SQL, timeouts, turn-cap endings) and assert that no observation string ever contains either marker. This is the cheapest possible check on the project's top invariant and it catches the plumbing leaks (10 and 11 above) that code review tends to miss.

---

## 4. The `final_answer` contract

### 4.1 Options

| | A. SQL only | B. Value only | C. Either |
|---|---|---|---|
| How verified | Execute answer SQL, compare result sets | Parse the value into a result set, compare | Both paths, one comparator |
| Verifier strictness | Highest; no text tolerance needed | Needs tolerant matching rules, which are a leak surface | Same as B for the value path |
| Multi-row answers | Trivial | A 1.5B model must transcribe rows into JSON without error; transcription failures become false denials unrelated to SQL skill | Model can choose SQL for tables |
| Guessability | Not removed: `SELECT 0` is a constant guess in SQL clothing | Constant guesses possible | Same |
| What the model learns | To write a correct query; it may never read results | To query, read and report; closest to end-user question answering | Both, and which one it drifts to is itself an observable |
| Fit with CLAUDE.md | Contradicts "may be a value/short answer" | Contradicts "compares execution results of the model's answer vs the gold SQL" | Matches |

### 4.2 Recommendation

**[REC] Option C, with a single comparison function.** A SQL answer is executed verifier-side into a result set. A value answer is parsed by a strict typed parser into a result set (scalar becomes 1x1, list becomes n x 1, list of lists becomes n x m). Both then go through the **same** result-set comparator. All tolerance lives in that comparator's per-cell normalisation (section 5). There is no second fuzzy text-matching path, no substring matching, and no number extraction from prose. One comparator means one audit surface and one set of property tests.

This is consistent with CLAUDE.md and with the skill's instruction to keep tolerant matching "as narrow as the tasks allow".

Supporting rules:

- `final_answer` is always terminal when it parses as a tool call. No feedback of any kind follows it, so it cannot be used as an oracle.
- Answer SQL goes through the same sandbox as `execute_sql`, uncapped for display purposes but with a verifier-side hard ceiling (rows and execution budget). Exceeding the ceiling is a mismatch, not a crash.
- A value answer has a maximum size (cells and characters). Oversized answers are a mismatch.
- The log records `answer_kind` (sql or value) for every episode. Whether RL shifts the policy from one to the other is worth reporting, and an asymmetric shift is a reward-hacking signal.

**[SIGN-OFF] Explicit answer kind.** The contract says `final_answer(answer)`. If `answer` is a bare string, the environment has to guess whether `"SELECT ..."` is a query or a text value, and guessing is leniency. I recommend the call carry an explicit discriminator (for example a `kind` field with values `sql` or `value`). That adds an argument to a tool signature the architecture contract calls stable, so it needs the owner's approval before the parser is written.

**Incentive check.** Under option C the policy will gravitate to whichever path is easier to satisfy. With a single comparator and the mutation lint from 2.4, the two paths should be close to equally strict. If the audit shows the value path rewarding wrong reasoning more often than the SQL path, that is a finding to document and fix, not a reason to remove the path quietly.

---

## 5. Verifier edge cases

Rule adopted, and what breaks if it is wrong. FP = reward for a wrong answer; FN = reward withheld from a right one. FPs are worse for training because the policy optimises them; FNs cap achievable success and add noise.

| # | Case | Rule I would adopt | If wrong |
|---|---|---|---|
| 1 | NULL | NULL equals NULL as a value. NULL never equals `''`, 0, or the strings 'NULL' / 'None'. JSON `null` maps to NULL | Coercing to `''` or 0: FP (empty-answer policy scores). NULL never equal: FN on legitimate nullable results |
| 2 | int vs float | Compare numerically: 3 equals 3.0 | Strict type equality: FN |
| 3 | Float tolerance | Applies **only when the gold cell is a float**. Integers compare exactly. For SQL answers a tight absolute/relative tolerance. For tasks with stated rounding, tolerance is half a unit in the last stated place (`decimals` on the task) | Relative tolerance applied to integers: FP (4012 accepted for 4013). No tolerance: FN from float formatting |
| 4 | Numeric-looking text | Text matching a canonical number pattern compares as a number ('2024' equals 2024), **except** text with leading zeros, which stays text ('00123' is not 123) | No coercion: FN (`substr` returns text, `strftime` returns text). Coercing leading-zero codes: FP between distinct codes |
| 5 | Units and separators in value answers ('5人', '12,345', '25%') | Rejected in v0.1; the prompt asks for bare values | Stripping units: mild FP risk and a larger rule surface. Rejecting: FN, measurable in the audit. Widen only with evidence |
| 6 | Booleans | JSON `true` / `false` never equal 1 / 0 | Python treats `True == 1`: FP on any gold count of 1 |
| 7 | Non-finite and huge numbers | NaN and infinities never match. Integers compare as integers, never via float | NaN breaks reflexivity and multiset counting. Float comparison of big integers: FP above 2^53 |
| 8 | Duplicate rows | Multiset equality | Set semantics: FP for join fan-out and missing DISTINCT |
| 9 | Column count | Must match exactly | Accepting supersets: FP and it rewards `SELECT *` |
| 10 | Column order | Positional, with the question stating the output order | Permutation-invariant matching: FP when two columns share a domain (min/max swapped). Strict with vague questions: FN |
| 11 | Column names | Ignored | Comparing aliases: FN |
| 12 | Row order | Order-sensitive iff the gold has a **top-level** ORDER BY, recorded per task as `order_sensitive` at authoring time rather than inferred by searching the SQL text | Text search for "ORDER BY" misfires on window functions and subqueries. Missing sensitivity: FP on "in order" questions. Spurious sensitivity: FN |
| 13 | Ties under ordered comparison | Verifier stays exact; lint guarantees no ties among gold sort keys | Without the lint: FN and platform-dependent verdicts |
| 14 | LIMIT with a tie at the boundary | Lint rejects the task (2.4) | Arbitrary gold: both FP and FN, and a determinism violation |
| 15 | Empty set vs error | Error never matches. Empty equals empty in the comparator, but lint guarantees gold is never empty, and the verifier asserts it | Error equals empty: FP and it trains the policy to emit errors |
| 16 | Gold fails to execute | Infrastructure exception; episode invalid | Treating as mismatch hides a broken task; treating "both failed" as equal is FP |
| 17 | Scalar vs 1x1; flat list | Scalar is 1x1. A flat list is n x 1, except that when the gold is a single row with k > 1 columns a flat list of length k is accepted as that row | Rejecting the flat single row: FN on a natural answer form. The rule is driven by gold shape and cannot be satisfied without all values |
| 18 | Dates | **Gold-driven**: only when the gold cell is a canonical ISO date is the answer cell parsed against a closed list of renderings (YYYY-MM-DD, YYYY/MM/DD, YYYY/M/D, YYYY年M月D日). Ambiguous forms such as 03/05/2024 are not accepted. A datetime does not equal a date | No normalisation: FN on value answers. Open-ended date parsing: FP |
| 19 | Unicode | NFKC plus trim of leading/trailing whitespace on text cells. NFKC already maps full-width alphanumerics, half-width katakana and the ideographic space | No NFKC: FN (ＵＳＢ vs USB). Stronger folding: FP |
| 20 | Things NFKC must not be extended to do | No hiragana/katakana folding, no removal of internal spaces ('山田 太郎' is not '山田太郎'), no case folding, no kanji-variant folding (髙/高, 齋/斎/斉) | Each merges distinct entities: FP |
| 21 | Dash and tilde look-alikes (〜 vs ～, ー vs － vs −) | Not normalised by the verifier; generator lint bans these code points from data values | Otherwise FN that are nearly invisible when auditing |
| 22 | Float cells inside a multiset | Tolerance and hashing do not mix: use explicit matching for small results rather than rounding-then-hashing | Rounding-boundary FN that appear and disappear across platforms |
| 23 | Mixed types within a column | Normalise per cell, not per column | SQLite is dynamically typed; per-column inference gives FN |
| 24 | Percent vs fraction | Question specifies; verifier strict | Stripping '%': FP between 25 and 0.25 |
| 25 | Oversized answer result | Verifier-side ceiling; exceeding it is a mismatch | Crash or unbounded memory; not a reward error but a training outage |

**Property tests the Hypothesis suite should include beyond the five in the skill:**

- Metamorphic negatives: changing one cell to a different normalised value, adding a row, removing a row, duplicating a row, adding a column, or swapping two same-typed columns each break the match.
- Metamorphic positives: renaming columns, permuting rows of an order-insensitive result, and applying NFKC-equivalent rewrites each preserve it.
- Totality: the comparator never raises on arbitrary JSON input; it returns a mismatch.
- No null-policy answer from 3.2 matches any generated non-trivial gold.
- Direction: because rules 3, 17 and 18 are gold-driven, the comparator is not symmetric. Tests should call it in the (gold, answer) direction explicitly and should not assert symmetry.

**[SIGN-OFF]** Rules 5, 10, 17 and 18 are my reading of "tolerant scalar/text matching (documented rules)" and "date formats", which CLAUDE.md leaves unspecified. They should be written into the verifier's rule document and approved before implementation, since every later change triggers a full re-audit.

---

## 6. Japanese-specific design

### 6.1 Where the Japanese lives

| Option | Substance | Cost |
|---|---|---|
| a. Japanese questions over English data | Low. Tests translation of the question only | None |
| b. Japanese data values, English identifiers | High. Adds value grounding across scripts, which is where real Japanese databases are hard | Verifier needs NFKC; generators need Japanese name lists |
| c. Romaji-abbreviated identifiers (`m_shohin`, `tdfk_cd`, `sakujo_flg`, `juchu_kbn`) | High and distinctive. This is what many Japanese enterprise schemas actually look like | One schema's worth of authoring |
| d. Kanji identifiers (`顧客`.`氏名`) | Realistic in places, but quoting and tokenisation will dominate failures for a 1.5B model | High noise |

**[REC]** (b) for most schemas, (c) for exactly one schema (`zaiko`), and none of (d). Keep at least one schema with all-English values as a control, so question language and data language can be separated.

The romaji schema is the most distinctive idea in this section. `m_` for master tables, `t_` for transaction tables, `_cd` / `_kbn` / `_flg` suffixes and abbreviations like `tdfk` (都道府県) are opaque to a model with English priors and readable to anyone who has worked on Japanese systems. It may be the one place where the Japanese question is *easier* than the English one, because 「受注」 maps to `juchu` and "order" does not.

### 6.2 Column names

**[REC]** English identifiers by default. The interesting difficulty for the JA track is then cross-lingual schema linking: 「退会」 has to be mapped to `withdrawn_at`, 「定価」 to `list_price`. That is a real skill and it is what a JA-vs-EN gap would mostly be measuring.

### 6.3 Script and matching traps worth building in

| Tag | Trap | Example |
|---|---|---|
| `kyoto-tokyo` | Substring matching on Japanese place names | `LIKE '%京都%'` also matches 東京都. An authentic bug |
| `pref-suffix` | Question says 大阪, data says 大阪府 | Equality fails; the model must look |
| `kana-sort` | 五十音順 needs the kana column | ORDER BY on kanji gives code-point order |
| `name-space` | '山田 太郎' vs '山田太郎' | Equality on a retyped name fails |
| `width` | One deliberately un-normalised column (full-width digits, half-width kana) | Filter literal must match stored bytes. Keep to one or two tagged columns; all other data should be clean |
| `ja-values` | Categorical values stored in Japanese, asked about in English | 'signal failure' vs '信号故障' |
| `boundary-words` | 以上 / 以下 / 未満 / 超, 以前 / 以降 / より前 | 「5件以上」 is at least 5. An English "more than 5" paired with it is a gold mismatch. This is the most common JA authoring bug to expect |
| `ja-numerals` | 1万円, 3千件, full-width digits in the question | Must become 10000 in SQL |
| `fiscal-year` | 年度 (April start) | 「2023年度」 is 2023-04-01 to 2024-03-31. The English version must spell the range out |

EN questions that need a Japanese literal with no English column can quote it verbatim ("customers whose name is '山田 太郎'"). Bilingual analysts write exactly this.

### 6.4 Era dates and counters

- **Era dates. [OPEN]** Two levels. Light: the question uses 和暦 (「令和5年の売上」) while data stays Gregorian; the model converts. Heavy: one legacy column stores era text such as 'R05.04.12'. I would include the light form on a small tagged share of JA tasks (around 5%) and put the heavy form only in `zaiko`, if at all. The English twin of such a task has no era expression, so these tasks are intentionally asymmetric and should be reported separately from the paired comparison.
- **Counters. [REC]** JA questions should use the right counter (何件, 何人, 何点, 何冊, 何駅); a question that uses 何個 for everything reads as machine translation. Answers remain bare numbers under verifier rule 5. If the audit shows many JA false denials of the form '412人', that is evidence for widening the rule, and widening means a re-audit.

### 6.5 Authoring checklist for JA questions

**[REC]** A human check per task, since no automated check exists for this (architecture-contract weak point 4): boundary words agree with the gold operators; counters are natural; register varies across the suite; the question was written from the intent, not translated from the English sentence; no relative dates; a native reader would not find it stiff. Review the first 50 seed tasks before scaling the suite, so systematic problems are caught at 50 tasks instead of 300.

### 6.6 What would be interesting to report

1. **Paired JA/EN outcomes.** Every task exists in both languages over the same database, so report the 2x2 per-task table (both solved, EN only, JA only, neither). A paired test on the discordant cells is far more sensitive than comparing two percentages, which matters with held-out sets this small.
2. **Does RL narrow or widen the gap?** Baseline gap vs post-RL gap, with the same pairing.
3. **Question language by value language.** A 2x2 of question language against whether the needed literal is stored in the same language. My guess is that the gap is concentrated in the mismatched cells, meaning it is a value-grounding gap more than a question-understanding gap. That would be a more specific finding than "JA is N points lower".
4. **Failure taxonomy by language.** Format failure, schema linking, literal grounding, SQL logic, turn cap. Counted from logged episodes with scripted rules, not judged by a model.
5. **Turns to success by language.** Whether JA episodes need more probe queries.
6. **The `zaiko` reversal**, if it happens.

**[SIGN-OFF]** A cross-lingual transfer ablation (train on EN questions only, evaluate JA, and the reverse) would be a strong result but adds training runs beyond the plan's evidence matrix. Optional; owner decides whether the compute is worth it.

---

## 7. Observation design

### 7.1 `inspect_schema`

| Option | For | Against |
|---|---|---|
| Raw `CREATE TABLE` DDL | Compact; models have seen a great deal of it; carries types, keys, nullability | None significant |
| Column table with types | Readable | More tokens for the same content |
| DDL plus sample rows | Large help with literal formats | Leaks first rows (first-row lottery); removes the need for probe queries, which shortens episodes and weakens the multi-turn premise; costs tokens |
| DDL plus column statistics | Very helpful | Does the model's exploration for it |

**[REC]**

- `inspect_schema(table)` returns that table's DDL, including primary keys, declared foreign keys and NOT NULL, with no comments and **no sample rows**. A few foreign keys are deliberately undeclared (tagged `implicit-fk`), as in real legacy databases.
- Value discovery stays a deliberate action (`SELECT DISTINCT status FROM orders`). That is the behaviour that makes G2 tasks multi-turn.

**[OPEN] What `inspect_schema()` with no argument returns.** The contract says "schema detail for a table (or listing)". Two readings:

- Table names only. Redundant with the reset observation; forces one call per table. A four-table task then spends four of eight turns on inspection, and L4 becomes turn-limited rather than skill-limited.
- A compact overview: one line per table listing column names, without types or keys.

I lean to the overview. It still requires a call (reset stays names-only), and it keeps the eight-turn budget workable: overview, one or two detail or probe calls, query, answer. The owner should decide, because it changes how much inspection the environment demands.

**[SIGN-OFF] Sample rows as a config knob.** If sample rows are ever enabled, the setting changes difficulty substantially. The sanctioned lever for the 30-60% band is the task mix. Using an observation setting as a second difficulty lever goes beyond the plan and would need approval, and in any case must be frozen with env v0.1.

### 7.2 `execute_sql` output

**[REC]**

- Format: a header line and delimited rows, then a footer. Not JSON objects per row, which repeat every key and waste tokens.
- Footer states the count explicitly: `(3 rows)`, `(0 rows)`, or `(showing 20 of 1,532 rows)`. The total is information about the model's own query, not about the gold. Counting stops at a ceiling ("more than 10,000 rows").
- Per-query cap of 20 rows. Cells truncated at about 60 characters with a visible marker. Wide results truncated at about 12 columns with a note.
- A hard character cap per observation as a backstop.
- The executor must fetch incrementally up to the cap and never materialise a full result; a careless cross join here is 100 million rows.
- Each observation carries a turn counter ("turn 5 of 8"). A 1.5B model will not count turns reliably and the counter leaks nothing.

**[OPEN] "Per-episode" row cap.** CLAUDE.md says "per-episode result-row cap". With a 20-row per-query cap and eight turns, at most 140 rows can ever be displayed in an episode, which is an implicit per-episode bound. An explicit cumulative budget would also stop LIMIT/OFFSET paging, but adds a mechanism where exploration can exhaust the budget and blind the final query. I would start with the implicit bound and state it in the docs. Owner to confirm that reading.

### 7.3 Error wording

Principle: an error describes **the model's own action** and nothing else.

| Situation | Observation | Notes |
|---|---|---|
| Unparseable tool call | A fixed message naming the structural problem (no fenced block found; more than one block; invalid JSON at a position; unknown key) and restating the expected form in one line | Deterministic templates. Do not echo long model output back |
| Unknown tool or bad argument | Names the valid tools and required arguments | |
| SQL error | SQLite's own message, passed through (`no such column: o.customer`) | Safe: the database contains no gold. Strip file paths and tracebacks. No "did you mean" suggestions |
| Blocked statement | "Only SELECT and WITH statements are allowed." | |
| Resource limit | "Query exceeded the execution limit." | |
| Empty result | `(0 rows)` | Visibly different from an error |
| `final_answer` | No observation, ever | Terminal. Never a verdict, never a shape hint |

Every malformed turn consumes a turn. Otherwise malformed output becomes a free action.

The structural safeguard matters more than the wording: the code that builds observations should have no access to the object holding the gold. The canary test in 3.4 verifies it.

**[SIGN-OFF] Deterministic execution limit.** CLAUDE.md specifies a per-query timeout. A wall-clock timeout makes a borderline query succeed on a fast machine and fail on a slow CI runner, which conflicts with "no time-dependent behaviour". SQLite supports a progress callback that can abort after a fixed number of virtual-machine steps; a step budget is deterministic. I recommend the step budget as the primary limit, with a generous wall-clock limit kept only as a safety backstop that should never fire in practice.

### 7.4 Context budget over eight turns

All figures are rough estimates, to be replaced by measurement with the real tokenizer in Phase 1. Japanese text generally costs more tokens per character than English.

| Component | Estimated tokens |
|---|---|
| System prompt and tool documentation | 350-500 |
| Few-shot episodes (2-3) | 1,200-2,400 |
| Question and table names | 40-100 |
| Model turn | 60-150 |
| Overview observation | 150-300 |
| One table's DDL | 80-200 |
| A 20-row, 4-column result | 250-500 |
| Typical 4-5 turn episode, total | about 3,000-4,500 |
| Worst-case 8-turn episode, total | about 7,000-8,000 |

The model's context window is not the binding constraint. Training cost is: GRPO processes whole trajectories, G of them per task, and sequence length drives both GPU memory and rollout time on a 24GB card. The few-shot block is the largest fixed cost, which raises a question:

**[OPEN] Does the trained policy use the same prompt as the baseline, few-shots included?** If yes, the comparison is the cleanest possible (same prompt, with and without the adapter), and the baseline success rate *is* the initial policy's success rate, so the 30-60% band directly predicts the initial fraction of mixed groups. If the trained policy uses a shorter prompt, training is cheaper but the comparison conflates prompt and training, and the band no longer describes where training starts. I lean to the same prompt.

Do not truncate history mid-episode. Cap observation size instead; it keeps episodes deterministic and reproducible.

---

## 8. What will go wrong

Ordered by likelihood times damage. Each has the cheapest check that would catch it early.

**1. The baseline misses the band, or lands in it with a bimodal per-task distribution.**
Likely cause is the tool protocol rather than SQL: SQL inside a JSON string, one call per turn, eight turns. An aggregate in the band can still mean most tasks sit at 0% or 100%, which starves GRPO.
*Check:* as soon as the 50 seed tasks exist, run the untuned model eight times per task and look at the per-task success histogram and a failure breakdown (parse failure, SQL error, wrong answer, turn cap). Do this before authoring the other 250 tasks. **[SIGN-OFF]**: this is a pilot measurement earlier than the Phase 3 baseline; it informs authoring and is not a reported number.

**2. The evaluation is too small to detect a realistic improvement.**
At a 45% success rate, a 95% interval on one measured rate is about plus or minus 13 points with 60 held-out tasks, 10 with 100, 8 with 150, and 7 with 200. JA/EN and per-difficulty cells are several times smaller. The three-seed standard deviation captures training-seed variance, not task-sampling variance. A true gain of 8 points could be reported as "inconclusive" by construction.
*Check:* do this arithmetic now and fix the held-out size before authoring. Within the 300-500 band that argues for a suite near the top of the band and a held-out share well above a token 20%. Use paired per-task comparisons (baseline vs RL on the same tasks) to recover power. **[OPEN]**: held-out fraction.

**3. Verifier false rewards through the value-answer path and shape rules.**
Type coercion, superset matching and capped-result comparison are each a one-line mistake and each trains the policy toward the bug.
*Check:* write the rule table (section 5) and get it approved before writing the comparator; run the null-policy audit in CI from the first day tasks exist; seed the 100-episode audit pool with deliberate near-misses.

**4. TRL `GRPOTrainer` does not fit multi-turn environment rollouts as cleanly as the plan assumes, and adapter sync to vLLM goes stale.**
I have not verified how the pinned TRL version handles externally generated multi-turn trajectories; its default shape is prompt, completion, reward function. The LoRA sync is already listed as a known weak point.
*Check:* a one-day spike before Phase 4: run the trainer on a stub two-turn environment and confirm the loss covers the model's tokens in every turn and only those. For sync, stamp each rollout with an adapter version and compare a fixed greedy probe between trainer-side and vLLM-side generation after every sync.

**5. Task defects: ambiguity, gold bugs, ties.**
Hand-written and LLM-synthesised tasks will contain errors; public text-to-SQL benchmarks are known to. Each defect is a permanent false denial.
*Check:* the task linter from 2.4, run on every task on every data seed, plus a second-solver agreement check on a sample.

**6. Failures are dominated by format, and the baseline is accused of being a strawman.**
Qwen2.5 has a native tool-call format in its chat template. A custom fenced-JSON protocol works against that prior, so the "strong" baseline may be weaker than the model's best.
*Check:* in the pilot, measure the parse-failure rate. **[OPEN]**: whether the fenced-JSON format in CLAUDE.md is a hard requirement or whether the model's native tool-call syntax may be used with the same strict parsing. Changing it is a protocol change; raising it now is cheaper than defending the baseline later.

**7. Answer memorisation on a fixed database.**
Train reward rises, held-out stays flat, episodes shorten. This is likely the first "hack" to appear, and on a fixed database it is nearly guaranteed with a few hundred training tasks seen repeatedly.
*Check:* evaluate on held-out every N steps from the first run; log whether rewarded answers were ever produced by a query in that episode; adopt re-seeded fact tables (3.3) if approved.

**8. The JA track turns into noise.**
Translated-sounding questions, boundary-word mismatches against gold, and unequal token budgets make the JA/EN gap uninterpretable.
*Check:* native review of the first 50 seed tasks with the checklist in 6.5; lint that both languages of a task share a split; report paired results.

**9. Determinism breaks across machines.**
Different SQLite builds on the Mac and the GPU box, wall-clock timeouts, row order of unordered results, generator dependence on library versions.
*Check:* the generator emits a content hash of the canonical database dump and CI asserts it on two operating systems; record the SQLite library version in the env version string; run the same eval twice and diff.

**10. The gallery comes out thin, or gold leaks through plumbing.**
Two low-probability, high-cost items. First: a well-hardened environment may produce fewer than three organic hacking cases, while the campaign skill forbids manufacturing them and the definition of done requires three. Second: gold reaching an observation through an exception string or an `info` echo.
*Check:* the canary test for the leak. For the gallery, **[OPEN]**: the owner should decide in advance what counts. The shaping-term ablations the plan already mandates are the natural source of organic cases; pre-training audit findings are appendix notes only. I do not recommend leaving known holes open to harvest cases.

Also worth a line each: a prefix-based SELECT/WITH whitelist is bypassable by `WITH ... DELETE` (use the authorizer and a read-only connection); recursive CTEs can run forever (the step budget handles it); schema and task data files missing from the wheel (already covered in build-and-env).

---

## 9. Decisions needed from the owner

### Needs sign-off (goes beyond or deviates from CLAUDE.md)

| # | Item | Section |
|---|---|---|
| S1 | Extra task-record fields: `task_id`, `template_id`, `grounding`, `trap_tags`, `order_sensitive`, `decimals` | 2.1 |
| S2 | Optional per-language gold SQL for tasks projecting bilingual columns | 2.5 |
| S3 | Re-seeded fact tables: one task instantiated on several data seeds | 3.3 |
| S4 | Explicit `kind` discriminator on `final_answer` (changes a stable tool signature) | 4.2 |
| S5 | The specific tolerant-matching rules (units rejected, positional columns, flat-list row, gold-driven date parsing) | 5 |
| S6 | Deterministic step budget as the primary query limit instead of a wall-clock timeout | 7.3 |
| S7 | Sample rows in `inspect_schema` as a configurable knob, and whether it may be used to hit the band | 7.1 |
| S8 | A pilot run of the untuned model on the 50 seed tasks during Phase 1 | 8.1 |
| S9 | Optional cross-lingual transfer ablation (extra training runs) | 6.6 |

### Open questions

| # | Question | Section |
|---|---|---|
| O1 | Which schema is the fully held-out one (my pick: `hotel`), decided now | 1.5 |
| O2 | Spider/BIRD: adapt question text, or use as pattern inspiration only; licence check | 1.5 |
| O3 | Numeric pass thresholds for the null-policy audit | 3.2 |
| O4 | What `inspect_schema()` with no argument returns: names only, or a column overview | 7.1 |
| O5 | Whether the implicit bound (20 rows x turn cap) satisfies "per-episode row cap" | 7.2 |
| O6 | Whether the trained policy uses the same prompt as the baseline, few-shots included | 7.4 |
| O7 | Held-out fraction and total suite size, given the power arithmetic | 8.2 |
| O8 | Fenced-JSON protocol vs the model's native tool-call format | 8.6 |
| O9 | Era dates: question-side only, or also stored in one legacy column | 6.4 |
| O10 | What counts toward the three gallery cases if organic hacks are scarce | 8.10 |

### Recommendations that fit the plan as written

Build `shop` then `transit`; eight schemas total; fictional entities; L1-L5 as the difficulty tag; stratum-only mix tuning aimed at the middle of the band; the task linter including the mutation lint; the extended null-policy audit in CI; the canary leak test; option C for `final_answer` with a single comparator; DDL without sample rows; delimited row output with explicit counts and a turn counter; English identifiers with Japanese values plus one romaji-identifier schema; paired JA/EN reporting; native review of the first 50 JA questions.
