"""Freeze a train/eval split of the current task suite.

    uv run python scripts/freeze_split.py --version v0.1-dev --seed 20261022 --eval-fraction 0.4

Writes toolwright_rl/envs/sql/splits/<version>.json and refuses to overwrite an existing
version: a frozen split is never edited. To change the suite, freeze a new version.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from toolwright_rl.envs.sql.splits import build_manifest
from toolwright_rl.envs.sql.tasks import load_tasks

SPLITS_DIR = Path(__file__).resolve().parent.parent / "toolwright_rl" / "envs" / "sql" / "splits"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eval-fraction", type=float, required=True)
    args = parser.parse_args()

    path = SPLITS_DIR / f"{args.version}.json"
    if path.exists():
        raise SystemExit(f"{path} exists. Frozen splits are never overwritten.")
    tasks = load_tasks()
    manifest = build_manifest(args.version, tasks, seed=args.seed, eval_fraction=args.eval_fraction)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    by_id = {t.task_id: t for t in tasks}
    for side in ("train", "eval"):
        mix = Counter((by_id[i].schema_id, by_id[i].difficulty_tag) for i in manifest[side])
        print(f"{side}: {len(manifest[side])} tasks  {dict(sorted(mix.items()))}")
    print(f"eval sha256: {manifest['eval_sha256']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
