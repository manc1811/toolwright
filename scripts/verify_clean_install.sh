#!/usr/bin/env bash
# Prove that Toolwright installs and runs standalone: a fresh venv, a real (non-editable)
# install, run from a directory that is not the repo checkout.
#
# Usage:
#   scripts/verify_clean_install.sh <path-to-repo | path-to-wheel | package-name>
#
# Checks:
#   1. the core install pulls in no heavyweight training dependency;
#   2. the package imports from outside the repo and reports its version;
#   3. the README quickstart runs verbatim and is under 20 lines;
#   4. schemas and task files shipped inside the package;
#   5. the same episode gives the same record twice (determinism out of the box).
#
# Set PYTHON to choose the interpreter (default: python3).

set -euo pipefail

TARGET="${1:?usage: verify_clean_install.sh <path-to-repo | path-to-wheel | package-name>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
if [ -e "$TARGET" ]; then
    TARGET="$(cd "$(dirname "$TARGET")" && pwd)/$(basename "$TARGET")"
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT
export TOOLWRIGHT_CACHE_DIR="$WORKDIR/cache"

echo "==> Fresh venv in $WORKDIR/venv ($("$PYTHON" --version))"
"$PYTHON" -m venv "$WORKDIR/venv"
# shellcheck disable=SC1091
source "$WORKDIR/venv/bin/activate"
python -m pip install --quiet --upgrade pip

echo "==> pip install $TARGET (core only, no extras)"
pip install --quiet "$TARGET"

echo "==> Check 1: no heavyweight dependency in the core install"
LEAKED="$(pip list 2>/dev/null | grep -iE '^(torch|transformers|trl|peft|vllm|accelerate|wandb|numpy) ' || true)"
if [ -n "$LEAKED" ]; then
    echo "FAIL: heavyweight packages were installed:"
    echo "$LEAKED"
    exit 1
fi
pip list 2>/dev/null | sed 's/^/    /'

cd "$WORKDIR"

echo "==> Check 2: import from outside the repo"
python -c "import toolwright_rl; print('    toolwright_rl', toolwright_rl.__version__, 'from', toolwright_rl.__file__)"
python -c "import toolwright_rl, sys; sys.exit('FAIL: imported from the checkout') if toolwright_rl.__file__.startswith('$REPO/toolwright_rl') else None"

echo "==> Check 3: README quickstart, verbatim"
python - "$REPO/README.md" > quickstart.py <<'PY'
import re
import sys

text = open(sys.argv[1], encoding="utf-8").read()
section = text.split("## Quickstart", 1)[1]
print(re.search(r"```python\n(.*?)\n```\n", section, re.DOTALL).group(1))
PY
LINES="$(grep -cve '^[[:space:]]*$' quickstart.py)"
echo "    quickstart has $LINES non-blank lines"
if [ "$LINES" -ge 20 ]; then
    echo "FAIL: the quickstart must be under 20 lines"
    exit 1
fi
python quickstart.py > quickstart.out
grep -q "^reward: 0.0 | success: False$" quickstart.out
grep -q "Answer submitted. The episode is over." quickstart.out
echo "    quickstart ran an episode end to end"

echo "==> Check 4: packaged data"
python - <<'PY'
from importlib import resources

import toolwright_rl

for anchor, suffix in (("toolwright_rl.envs.sql.schemas", ".py"), ("toolwright_rl.envs.sql.tasks", ".yaml")):
    names = sorted(p.name for p in resources.files(anchor).iterdir() if p.name.endswith(suffix))
    assert names, f"{anchor} has no {suffix} files in the installed package"
    print(f"    {anchor}: {names}")
assert len(toolwright_rl.load_tasks()) >= 50
PY

echo "==> Check 5: same seed, same record, twice"
python - <<'PY'
import toolwright_rl

action = '```json\n{"tool": "final_answer", "args": {"answer": "SELECT COUNT(*) FROM orders"}}\n```'
blobs = []
for _ in range(2):
    with toolwright_rl.make("sql") as env:
        blobs.append(toolwright_rl.run_episode(env, "shop-003", lambda _m: action).to_json())
assert blobs[0] == blobs[1]
print("    identical")
PY

echo "==> ALL CHECKS PASSED"
