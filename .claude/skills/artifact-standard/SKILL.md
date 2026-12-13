---
name: artifact-standard
description: Exact defensibility standard for Toolwright's three headline artifacts — the reward-hacking gallery, the baseline-vs-RL results table, and the pip-installable environment. Use when asking "is this result defensible", "is this gallery entry good enough", "can I put this number in the README", "what makes a table row invalid", "how do I document a reward hacking case", "is the installable-env artifact done", "is the quickstart really under 20 lines", "definition of done for artifacts", or before publishing/freezing any number, gallery entry, or release.
---

# artifact-standard — What the three headline artifacts must contain to survive a skeptical senior engineer

Toolwright ships three proof artifacts (plan.md "Proof artifacts"; CLAUDE.md "Definition of done"):

1. **Reward-hacking gallery** — ≥3 substantive documented cases, each an incident post-mortem.
2. **Baseline-vs-RL table** — held-out success rates with full statistical hygiene.
3. **Installable environment** — `pip install toolwright-rl` works standalone, quickstart <20 lines.

This skill is the acceptance test for each. An artifact that fails its checklist is **not done**, regardless of how much work went into it. The audience to design for is a skeptical senior engineer in a hiring panel who assumes every impressive number is rigged until traceability proves otherwise.

Project state as of 2026-07-12: **no code, no runs, no numbers exist yet.** Every command below that touches planned code is **[candidate]**. All examples in this skill are ILLUSTRATIVE TEMPLATES with placeholder values — never copy their shape with fake numbers; only real, traceable runs may fill them in.

---

## Artifact 1 — The reward-hacking gallery

The single most valuable artifact in the project (CLAUDE.md: "The single most valuable artifact is the reward-hacking gallery"; architect: depth of case-study judgment over breadth). It is written as **incident post-mortems**, not a list of bugs.

**Definition of done (CLAUDE.md):** ≥3 substantive documented cases, each covering symptom → diagnosis → fix → delta.

**Storage rule (CLAUDE.md "Engineering conventions"):** transcripts of notable episodes are checked into `docs/gallery/` as **rendered markdown at the moment they are found**. Hacking transcripts are perishable — capture immediately, polish later. [candidate] path: `docs/gallery/NN-<slug>.md`, one file per case.

### Required sections per gallery entry — all six, no exceptions

| # | Section | Must contain | Fails if |
|---|---|---|---|
| 1 | **Reproducibility header** | Run config filename (checked-in YAML per CLAUDE.md `training/configs/`), training seed, task id, env/verifier version, training step at which the episode was sampled, wandb run link — enough to regenerate the transcript | Any field missing; "I saw it in a run somewhere" |
| 2 | **Transcript** | The full rendered episode (via planned `toolwright_rl/render/`, per CLAUDE.md layout) — every tool call, every observation, the final answer, the reward assigned | Paraphrased or truncated transcript; reconstructed from memory |
| 3 | **Symptom** | What looked wrong in aggregate metrics or transcript review (e.g. reward up while held-out success flat) and how it was noticed | Symptom stated without the detection channel |
| 4 | **Root cause** | *Why the reward leaked* — which reward term or verifier comparison rule paid for behavior it shouldn't, traced to the specific mechanism | "Model gamed the reward" with no mechanism |
| 5 | **Fix** | The exact reward/verifier change (diff or precise description), and — mandatory (CLAUDE.md) — confirmation the **100-episode manual reward audit was re-run after the change** before any retrain | Fix described but re-audit not recorded |
| 6 | **Retrain delta — or honest caveat** | Measured before/after on the metric the hack inflated AND on held-out success, with seed(s) and run links; if no retrain happened yet, say exactly that ("fix landed, retrain pending") — an honest caveat beats an invented delta | Delta asserted without traceable runs |

**Substantive** means: the case reveals a real reward-design lesson (per the anticipated classes below), not a trivial parser typo. Padding the gallery with shallow entries to hit "≥3" fails the standard.

**Anticipated case classes** (from plan.md/CLAUDE.md + architect ranking — all are **anticipated traps**, none observed yet, since no training has run): degenerate-query lottery (SELECT-*/LIMIT/table-dump stumbling into result matches); shaping farming (inspect-schema spam, valid-SQL bonus farming, process reward dominating outcome); memorizing schema quirks instead of reading the question; parser-leniency exploitation (real but lower-priority per architect — include if observed, don't headline). GRPO pathologies (KL blowup, reward collapse, degenerate group advantage) belong in run notes and the anticipated-traps skill, not the gallery, *unless* they interact with a reward leak.

### Gallery entry — ILLUSTRATIVE TEMPLATE (placeholders only, no runs exist yet)

```markdown
# Case NN: <short-name-of-hack>            <!-- docs/gallery/NN-<slug>.md [candidate] -->

**Status:** ILLUSTRATIVE TEMPLATE — replace every <placeholder> with real values from a traceable run.

## Reproduce
- config: training/configs/<run-config>.yaml (commit <sha>)
- seed: <seed>   task: <task_id>   schema: <schema_id>
- env/verifier version: <toolwright_rl-version>   sampled at step: <step>
- wandb: <run-url>

## Transcript
<full rendered episode from toolwright_rl/render/, captured the moment it was found>

## Symptom
<what metric/transcript-review signal exposed it, e.g. "train reward rose X% over N steps
while held-out success stayed flat at XX.X%; transcript sampling at step <step> showed …">

## Root cause — why the reward leaked
<the specific reward term or verifier comparison rule that paid out, and the mechanism>

## Fix
<exact reward/verifier change + config/commit>
Re-audit: 100-episode manual reward audit re-run post-change — false-reward rate <X.X%> (audit log: <path>).

## Retrain delta
<hacked metric>: XX.X ± X.X → XX.X ± X.X   held-out success: XX.X ± X.X → XX.X ± X.X
(<n> seeds: <seeds>; runs: <urls>)
— OR honest caveat: "retrain pending as of <date>" / "single seed only; variance unknown".
```

### Gallery defensibility checklist (run per entry, then per gallery)

- [ ] All six sections present; reproducibility header complete (config + seed + task id + version + step + run link).
- [ ] Transcript is the real rendered episode, captured at discovery time, checked into `docs/gallery/`.
- [ ] Root cause names the specific reward term / verifier rule, not just "model cheated".
- [ ] Fix includes the post-change 100-episode re-audit record (CLAUDE.md: re-audit after ANY change to comparison logic).
- [ ] Delta is measured from traceable runs — or the caveat is explicit. No invented numbers, ever.
- [ ] Gallery-level: ≥3 entries and each is substantive (a real reward-design lesson).
- [ ] Entry was written when found, not reconstructed at writeup time.

---

## Artifact 2 — The baseline-vs-RL table

The headline claim of the project. The architect's evidence bar is the plan's **full matrix, nothing less** — this is the minimum, not an aspiration.

### Required contents (CLAUDE.md "Evaluation" + architect answer 3)

This table is the acceptance form of the evidence matrix; it must stay in sync with `measurement-and-honesty` §4's blocking checklist and `verifiable-reward-campaign` Gate 5.

| Requirement | Detail |
|---|---|
| Held-out tasks only | Success rate on the held-out task split (stratified by schema + difficulty). Train-set numbers never appear as headline results. |
| 3 training seeds, mean ± std | Every RL number. The baseline is deterministic-prompted but its eval sampling must be seeded; report its variance source honestly. |
| JA/EN split | Separate rows/columns for Japanese vs English questions (owner's bilingual angle). |
| Per-difficulty breakdown | By `difficulty_tag` from the task format. |
| Fully-held-out-schema probe | One schema never seen in training, reported separately (generalization probe). |
| Ablation table | Each process-shaping term (valid-SQL bonus, schema-inspection credit, turn penalty) on/off. |
| False-reward rate cited alongside | The verifier's measured false-reward rate from the 100-episode manual audit appears next to the table — a success-rate claim is only as good as the verifier behind it. |
| Traceability | Every number maps to a committed run-config YAML + wandb link recorded in `docs/runs.md` [candidate]. CLAUDE.md: "no numbers in docs without a traceable run." |
| Baseline strength stated | Note that the baseline is the strong prompted variant (few-shot + self-correction, same turn cap) and that it passed the 30–60% held-out success gate before the suite was frozen. |

**Interpretation bar (architect answer 1):** the RL-vs-baseline effect must exceed seed variance to be claimed as a win. If it doesn't, report it as a negative/inconclusive result — that is an acceptable outcome; a rigged win is project failure.

### What makes a row INVALID — reject on sight

| Invalid row | Why |
|---|---|
| Train-set (or training-reward) numbers presented as success | Measures memorization + reward, not capability; the cardinal sin (see measurement-and-honesty skill) |
| Missing variance — single seed, or mean without ± std | Cannot distinguish effect from noise; violates the 3-seed bar |
| Eval split, task mix, or baseline prompt edited after freeze | Baseline-weakening; forbidden by CLAUDE.md guardrails and architect rule 2 |
| Untraceable run — no committed config YAML or no run link | "No numbers in docs without a traceable run" |
| Cherry-picked eval tasks or best-seed-only reporting | Same class as baseline-weakening |
| Verifier changed since the number was produced, without re-audit + re-run | The number's ground truth shifted under it |
| Claimed win where |Δ| ≤ seed std | Overclaiming noise; report as inconclusive instead |

### Table row — ILLUSTRATIVE TEMPLATE (placeholders only, no runs exist yet)

```markdown
<!-- ILLUSTRATIVE TEMPLATE — every value is a placeholder; fill only from traceable runs -->
| System            | Held-out overall | EN          | JA          | Easy | Med  | Hard | Held-out schema |
|-------------------|------------------|-------------|-------------|------|------|------|-----------------|
| Prompted baseline | XX.X             | XX.X        | XX.X        | XX.X | XX.X | XX.X | XX.X            |
| GRPO (3 seeds)    | XX.X ± X.X       | XX.X ± X.X  | XX.X ± X.X  | …    | …    | …    | XX.X ± X.X      |

Verifier false-reward rate: X/100 audited episodes (X.X%) — audit log: <path>, env v<version>.
Runs: seeds <s1>,<s2>,<s3> → configs training/configs/<...>.yaml, wandb <urls> (see docs/runs.md).
Baseline: strong prompted (few-shot + self-correction, same turn cap); passed 30–60% gate pre-freeze.
```

### Table defensibility checklist

- [ ] Held-out split only; the split + task suite were frozen before RL comparison and untouched since.
- [ ] 3 seeds, mean ± std, for every RL cell.
- [ ] JA/EN, per-difficulty, and held-out-schema breakdowns all present.
- [ ] Ablation table (each shaping term on/off) accompanies the headline table.
- [ ] False-reward rate from the ≥100-episode audit cited alongside, for the verifier version that produced the numbers.
- [ ] Every cell traceable: committed config YAML + run link in `docs/runs.md` [candidate].
- [ ] Baseline is the strong variant and its 30–60% gate result is recorded.
- [ ] Any claimed improvement exceeds seed variance; otherwise labeled inconclusive/negative — honestly.
- [ ] No row matches the INVALID table above.

---

## Artifact 3 — The installable environment

**Definition of done (CLAUDE.md):** `pip install toolwright-rl` works standalone, and a stranger can run a prompted agent against it in <20 lines from the README quickstart.

### Requirements

| Requirement | Source |
|---|---|
| Installs in a **fresh venv** with no pre-existing deps | CLAUDE.md "pip-installable standalone" |
| **No torch in the core** — `toolwright_rl/` has zero heavyweight deps; training deps live in the `[train]` extra | CLAUDE.md engineering conventions |
| README quickstart runs a prompted agent in **<20 lines** — count them; 20+ fails | CLAUDE.md definition of done / Phase 8 |
| Quickstart code is copy-pasted from the README and executed verbatim — not a cleaned-up variant | Otherwise the claim is untested |
| Deterministic out of the box: seeded data gen, seeded eval sampling, pinned deps | CLAUDE.md "Determinism everywhere"; architect rule 3 |
| Env tests are CPU-only / CI-friendly | CLAUDE.md Phase 0 |

### Clean-venv verification sequence — **[candidate]** (package not yet built as of 2026-07-12)

The full procedure, its packaging traps, and the scripted version (`.claude/skills/build-and-env/scripts/verify_clean_venv.sh`) are owned by `build-and-env` — keep this acceptance-time summary in sync with it.

```bash
# [candidate] — depends on planned packaging; re-verify verbatim once toolwright_rl is buildable
python3 -m venv /tmp/toolwright_rl-fresh && source /tmp/toolwright_rl-fresh/bin/activate   # interpreter must be >=3.11 per CLAUDE.md (python3 on this machine = 3.12.3, verified 2026-07-12)
pip install toolwright-rl                      # [candidate] from PyPI; pre-release: pip install <path-to-wheel>
python -c "import toolwright_rl"               # must succeed with NO torch installed:
python -c "import torch" 2>&1 | grep -q ModuleNotFoundError && echo "OK: core is torch-free"
# paste the README quickstart verbatim into quickstart.py (must be <20 lines), then:
python quickstart.py                     # a prompted agent completes an episode
deactivate && rm -rf /tmp/toolwright_rl-fresh
```

Run this on a machine (or container) that never had the dev environment — the dev box's site-packages can mask missing declared deps (**anticipated trap**; see build-and-env skill for packaging traps).

### Install-artifact defensibility checklist

- [ ] Fresh-venv sequence above passes end to end, on a non-dev machine.
- [ ] `import toolwright_rl` succeeds with torch absent; torch arrives only via `pip install "toolwright_rl[train]"` [candidate].
- [ ] Quickstart is <20 lines, copied verbatim from README, and actually runs an episode.
- [ ] Same seed → same data, same episode results, twice in a row (determinism check).
- [ ] Version installed matches the version cited by the table and gallery entries.

---

## Cross-artifact rule

The three artifacts must agree: the env version the table's numbers came from, the verifier version the false-reward rate was audited on, and the versions cited in gallery reproducibility headers must be consistent — or the discrepancy explicitly noted. A gallery fix that changed the verifier invalidates earlier table numbers until re-run (**anticipated trap**).

## When NOT to use this skill

- Deciding *how to measure* (splits, seeds, what counts as success, run logging discipline) → **measurement-and-honesty**.
- Designing or auditing the reward/verifier itself (leakage detection, audit protocol mechanics) → **reward-and-verification-discipline**.
- Interfaces and module layout (env API, tool protocol, verifier interface) → **architecture-contract**.
- What the RL/verifiable-reward concepts mean → **domain-reference**.
- Actually building/reproducing the venv, pinning deps, packaging mechanics → **build-and-env**.
- Deciding whether a run/experiment is in scope or diverges from plan → **plan-fidelity**.
- Sequencing the work with gates (what to run before what) → **verifiable-reward-campaign**.
- Diagnosing a live failure (why is training collapsing) → **anticipated-traps**.

Use *this* skill at the moment of publishing: "does this entry / row / release meet the bar?"

## Provenance and maintenance

Grounded in (as of 2026-07-12; no code or runs exist yet):
- **plan.md**: "Proof artifacts", "The hard parts" (gallery framing, honest baseline), Risk 1 (30–60% band, negative-result path).
- **CLAUDE.md**: "Definition of done" (all three artifact bars), "Evaluation" (full reporting matrix), "Engineering conventions" (docs/gallery/, docs/runs.md, traceable runs, no-torch core, determinism), "Reward design" (expected failure-mode classes), "Known risks/guardrails" (never weaken baseline, re-audit after verifier changes, capture transcripts immediately).
- **Architect answers**: #1 (effect > seed variance; honest negative acceptable, rigged win = failure), #2 (audit/baseline/determinism rules), #3 (full-matrix evidence bar incl. false-reward rate), #4 (anticipated trap classes and parser-leniency ranking), #5 (gallery as incident post-mortems).

All package paths are "planned layout per CLAUDE.md"; all commands touching the package are [candidate].

Re-verify: `grep -n "Definition of done" -A 10 /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/CLAUDE.md` — if the done-bar changed, update the checklists here.
