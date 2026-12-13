---
name: build-and-env
description: Recreate the Toolwright dev environment and verify TRUE pip-installability in a fresh venv. Use when setting up the project, writing or editing pyproject.toml, adding/pinning dependencies, deciding what goes in the [train] extra vs core, checking that "pip install toolwright-rl" works standalone, debugging "works in the repo but breaks after install", torch leaking into the core install, missing package data (schemas/tasks) in the wheel, or setting up ruff/pytest/CI without a GPU.
---

# build-and-env — Dev environment, dependency split, and clean-venv installability

> **STATUS (2026-07-12): NO CODE EXISTS YET.** The repo contains only `plan.md`,
> `CLAUDE.md`, and `.claude/` (this skill library) — no `pyproject.toml`, no `toolwright_rl/` package, no tests, no CI. Almost
> everything below is therefore **[candidate]**: the procedure to follow once code
> exists, derived from CLAUDE.md's planned layout and conventions. The few facts
> checkable today were actually checked and are marked **verified on this machine
> 2026-07-12**. Nothing here is observed history.

## Verified on this machine (2026-07-12)

| Fact | Value |
|---|---|
| `python3 --version` | Python 3.12.3 (`/usr/local/bin/python3`) — satisfies the CLAUDE.md "Python 3.11+" requirement |
| `python3.11` / `python3.13` | not installed; 3.12.3 is the only Python 3 on this machine |
| `python3 -m venv` | works |
| `pip` | 24.0 (framework Python 3.12) |
| Repo contents | `plan.md`, `CLAUDE.md`, and `.claude/` (skill library) — no `pyproject.toml`, no package, no `.git` in `toolgym-agentic-rl/` |

Re-verify with: `python3 --version && ls /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/`

## The one load-bearing rule: the dependency split

Per CLAUDE.md (Engineering conventions): **the env core (`toolwright_rl/`) has ZERO
heavyweight deps — no torch in `toolwright_rl/` itself.** It must be pip-installable
standalone (the "Definition of done" is literally `pip install toolwright-rl` works and a
stranger runs an agent in <20 lines). Training deps live in a **`[train]` extra**.

| Install | Gets | Must NOT get |
|---|---|---|
| `pip install toolwright-rl` (core) | stdlib-adjacent deps only — SQLite is stdlib (`sqlite3`); a YAML parser is the likely heaviest core dep **[candidate]** | torch, trl, peft, vllm, transformers, accelerate — any torch-class package, even transitively |
| `pip install "toolwright_rl[train]"` | core + torch/trl/peft/vllm-class packages for the GRPO pipeline (TRL `GRPOTrainer`, LoRA, vLLM rollouts per plan.md) | — |

Enforcement rules **[candidate]**:

- No module under `toolwright_rl/` may import anything from `training/` or any `[train]`
  package. `training/` imports `toolwright_rl`, never the reverse. One stray
  `from training.rollout import ...` inside `toolwright_rl/` drags torch into the core —
  this is the #1 way the split silently breaks (**anticipated trap**).
- Pin all deps (CLAUDE.md: "pinned deps", and the architect's determinism rule —
  "no unpinned deps"). Use exact pins (`==`) in whatever lock/constraints mechanism
  you adopt; at minimum pin in `pyproject.toml`. **[open]**: lockfile tool choice
  (pip-tools vs uv) is not decided in either ground-truth doc.
- Pin model revisions too (CLAUDE.md: "pinned model revisions") — that lives in run
  configs, not pyproject, but it is part of the same determinism contract.

## Recreate the dev environment [candidate — run once pyproject.toml exists]

```bash
cd /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl
python3 -m venv .venv                      # python3 = 3.12.3 on this machine, OK for "3.11+"
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[train,dev]"              # [candidate] extras names: [train] is mandated by
                                           # CLAUDE.md; a [dev] extra for ruff+pytest+hypothesis
                                           # is the conventional companion — confirm when
                                           # pyproject.toml is written
ruff check . && pytest                     # both must pass before any other work
```

Notes:

- Python 3.11+ and fully typed code are CLAUDE.md conventions — set
  `requires-python = ">=3.11"` in pyproject **[candidate]**.
- On a GPU box for training, the same commands apply; vLLM/torch wheels are
  platform-specific, which is exactly why they must be quarantined in `[train]`.
- This Mac has no CUDA GPU — core dev and all env tests must work here anyway
  (see next section). Only `[train]` runs need the 24GB-GPU envelope from CLAUDE.md.

## Tests and lint: CPU-only by design [candidate]

CLAUDE.md Phase 0 mandates **ruff + pytest + CI with env tests CPU-only (CI-friendly)**.
The planned test surface (CLAUDE.md "Engineering conventions" + Phase 1–2):

| Test | What it covers | GPU? |
|---|---|---|
| parser tests | strict tool-call parser edge cases (malformed JSON = error observation, not crash) | no |
| executor-guard tests | read-only connection, SELECT/WITH-only whitelist, timeout, row cap | no |
| verifier property tests | Hypothesis over result-set comparison (NULLs, floats, duplicates, empty sets) | no |
| episode-loop tests | reset/step/done contract | no |
| **mock-model integration test** | full episode loop end-to-end with a scripted fake model — the test that proves the env runs without torch installed at all | no |

The mock-model integration test doubles as the dependency-split canary: run it in a
venv with **core only** (no `[train]`). If it fails to import, training code leaked
into the core (**anticipated trap**).

CI implication: no GPU runner needed for the env. **[open]**: CI provider is not
specified in either doc.

## Clean-venv installability verification [candidate — the Definition-of-done check]

This is the check for "TRUE pip-installability": not `pip install -e .` in the repo,
but a fresh venv, a real (non-editable) install, and running from a directory that is
NOT the repo checkout. Run it before freezing env v0.1 (Phase 2), before any PyPI
upload (Phase 8), and after any change to pyproject/package data.

Exact commands (substitute a PyPI name for the path after release):

```bash
cd "$(mktemp -d)"                          # critical: leave the repo checkout
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl   # or: pip install toolwright-rl

# 1. NO torch-class package may have been pulled in — this MUST print nothing:
pip list | grep -i torch
pip list | grep -iE '^(trl|peft|vllm) '    # also must print nothing

# 2. Import must work from outside the repo:
python -c "import toolwright_rl; print(toolwright_rl.__version__)"   # [candidate] attr name

# 3. Run the README quickstart verbatim (the <20-line prompted-agent example from
#    CLAUDE.md's Definition of done). It must load a packaged schema + task and
#    complete an episode. [candidate] — quickstart does not exist yet.
```

Pass criteria: grep output empty for step 1, steps 2–3 exit 0. Any failure in step 3
that does NOT reproduce under `pip install -e .` in the repo is almost certainly a
packaging trap from the table below.

Scripted version: `.claude/skills/build-and-env/scripts/verify_clean_venv.sh` —
usage: `./verify_clean_venv.sh <path-to-repo-or-package-name>`
(headed `[candidate]` — syntax-checked 2026-07-12, cannot run until the package exists).

## Packaging traps — check each explicitly [all anticipated, none observed]

| Trap | Why it silently breaks | How to check |
|---|---|---|
| SQLite schema files and task YAML/JSON not shipped as package data | Works from the repo checkout (files are on disk) but the wheel omits non-`.py` files by default; a fresh-venv install has an empty `schemas/`/`tasks/` (planned layout per CLAUDE.md: `toolwright_rl/envs/sql/schemas/`, `toolwright_rl/envs/sql/tasks/`) | In the clean venv, outside the repo: `python -c "from importlib import resources; print([p.name for p in resources.files('toolwright_rl.envs.sql.tasks').iterdir()])"` — must be non-empty **[candidate anchors]**. Also inspect the wheel: `unzip -l dist/toolwright_rl-*.whl \| grep -E 'schemas\|tasks'` |
| Resources resolved relative to CWD instead of package location | `open("toolwright_rl/envs/sql/schemas/x.sql")` works when CWD is the repo root, breaks installed | Always load via `importlib.resources.files(...)`; the clean-venv procedure runs from `mktemp -d` specifically to catch this |
| Local-path or `file://` dependencies in pyproject | Installs on the dev machine, unresolvable for anyone else and rejected by PyPI | `grep -nE 'file://\|@ \.\|path *=' pyproject.toml` must be empty |
| Env core importing training code | Drags torch into `pip install toolwright-rl`, violating the zero-heavyweight-deps rule | `grep -rn "import training\|from training" toolwright_rl/` must be empty; plus the `pip list \| grep -i torch` check above |
| Extras leaking into core deps | torch-class package accidentally listed under `[project.dependencies]` instead of `[project.optional-dependencies.train]` | Read pyproject; then the clean-venv grep check is the backstop |

## When NOT to use this skill

- Deciding **what** the env/verifier/trainer interfaces look like → **architecture-contract**.
- Reward design, leakage checks, verifier audits → **reward-and-verification-discipline**.
- Whether a result/table/gallery entry is defensible → **artifact-standard** and **measurement-and-honesty**.
- Debugging a symptom in a running system (KL blowup, reward collapse, degenerate queries) → **anticipated-traps**.
- Scope questions ("should we add X?") → **plan-fidelity**.
- What the RL/env concepts mean (GRPO, RLVR, trajectories) → **domain-reference**.
- Sequencing the training campaign gate by gate → **verifiable-reward-campaign**.

## Provenance and maintenance

Grounded in: CLAUDE.md "Engineering conventions" (Python 3.11+ typed; zero heavyweight
deps in `toolwright_rl/`; `[train]` extra; pinned deps; CPU-only env tests; mock-model
integration test), CLAUDE.md "Architecture" (planned `toolwright_rl/` layout incl.
`envs/sql/schemas/` and `envs/sql/tasks/`), CLAUDE.md "Implementation phases" Phase 0
(ruff+pytest+CI, pinned deps) and Phase 8 (PyPI + quickstart), CLAUDE.md "Definition
of done" (`pip install toolwright-rl` standalone, <20-line quickstart), plan.md "Proof
artifacts" #4, and the departing architect's determinism rule (no unpinned deps).
Machine facts verified locally 2026-07-12.

Re-verify: `python3 --version && ls /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/ && cat /Users/user/Documents/Projects/portfolio-project/toolgym-agentic-rl/pyproject.toml 2>/dev/null || echo "pyproject.toml still does not exist — skill remains [candidate]"`
