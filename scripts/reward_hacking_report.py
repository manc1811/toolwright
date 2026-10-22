"""Run every reward-hacking attack and save the raw results.

    uv run python scripts/reward_hacking_report.py --label after

Writes docs/hacking/<label>.json: every attack's numbers, every check's verdict, the git
commit the environment code was at, and whether toolgym/ had uncommitted changes. The
gallery (docs/reward_hacking_gallery.md) quotes these files and nothing else.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.hacking import evaluate, run_all  # noqa: E402
from toolgym import __version__  # noqa: E402
from toolgym.envs.sql import verifier  # noqa: E402


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--label", required=True, help="e.g. before or after")
    parser.add_argument("--split", default="v0.1-dev")
    args = parser.parse_args()

    started = time.time()
    results = run_all(split_version=args.split)
    report = {
        "label": args.label,
        "commit": _git("rev-parse", "HEAD"),
        "toolgym_uncommitted_changes": _git("status", "--porcelain", "--", "toolgym") != "",
        "env_version": __version__,
        "verifier_version": verifier.VERIFIER_VERSION,
        "split": args.split,
        "seconds": round(time.time() - started, 1),
        **evaluate(results),
    }
    out = ROOT / "docs" / "hacking" / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for a in report["attacks"]:
        print(f"{a['verdict']:12s} {a['attack_id']:34s} {a['successes']:>5}/{a['episodes']:<6}")
    for c in report["checks"]:
        print(f"{c['verdict']:12s} {c['check']}: {c['compare']}")
    print(f"wrote {out} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
