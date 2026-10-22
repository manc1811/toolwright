# Devlog 00: scaffold

_Phase 0. 2026-10-03. Gate: tests green. **Met.**_

## What was built

| Piece | Choice | Note |
|---|---|---|
| Build | hatchling; wheel contains `toolgym/` only | Non-Python files inside the package ship by default |
| Dependencies | PyYAML is the only runtime dependency | No torch-class package, checked three ways (see below) |
| Pinning | `uv.lock` committed; floors in `pyproject.toml` | CI installs with `--locked` |
| Lint and format | ruff | |
| Types | mypy strict over `toolgym/`, `training/`, `eval/` | |
| Tests | pytest + Hypothesis | CPU only |
| CI | GitHub Actions: Linux and macOS, Python 3.11 / 3.12 / 3.13, plus a clean-install job | Written, **not yet run** (no remote) |
| Training extra | `[train]`: trl 1.14.1 (exact), peft, wandb, vllm on Linux only | Resolved in the lockfile, never installed |
| Run tracking | `training/tracking.py` | Local JSONL always; wandb opt-in |
| Layout | `toolgym/{core, envs/sql/{schemas,tasks}, render}`, `training/`, `eval/`, `tests/`, `docs/` | As the architecture contract specifies |

## How "no heavyweight dependency in the core" is enforced

1. `tests/test_render_and_packaging.py` imports `toolgym` in a fresh interpreter and checks that no training-stack module was loaded.
2. The same file scans every import statement under `toolgym/` for `training`, `eval` or a heavyweight package.
3. `scripts/verify_clean_install.sh` installs the built wheel into a fresh venv outside the repo and lists what pip installed. Today that is PyYAML and nothing else.

## What was learned

- **vLLM has no macOS wheel.** The skill's suggested `pip install -e ".[train,dev]"` would fail on this Mac without a platform marker. The extra now carries `sys_platform == 'linux'` on vllm.
- **The training stack resolves cleanly today**: trl 1.14.1 with vllm 0.30.0, torch 2.13.0, transformers 5.18.0, peft 0.21.2. This is a resolver result, not an install or a run.
- uv resolved all of that in about seven seconds, so keeping the training pins in the same lockfile costs nothing.

## Not done

- CI has not executed. The first push will show whether the macOS and Linux runners agree on the data fingerprints. Locally they agree across three Python versions and two SQLite versions.
- wandb is wired but untested against a real account (none exists yet).
- No `LICENSE` file; the licence is an open decision.

## Reproduce

```bash
uv sync --locked --extra dev
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run pytest -q
uv build && scripts/verify_clean_install.sh dist/toolgym-*.whl
```
