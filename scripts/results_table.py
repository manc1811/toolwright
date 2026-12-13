"""Build the baseline-vs-RL results table from evaluation runs. Never types a number by hand.

    uv run python scripts/results_table.py \\
        --baseline results/baseline-... \\
        --rl results/rl-seed0 results/rl-seed1 results/rl-seed2 \\
        --out docs/results_table.md

Each argument is a directory written by scripts/evaluate.py. The script refuses to mix
runs that are not comparable:

* every run must be on the eval side of the same frozen split, with the same eval-set
  hash and the same task list;
* every run must have finished all of its episodes;
* every run must use an audited verifier, unless --allow-unaudited is given, in which
  case the table is stamped NOT REPORTABLE at the top.

Reported for each row (overall, English, Japanese, each difficulty):

* baseline success rate (one deterministic run);
* RL success rate, mean and sample standard deviation across training seeds;
* the paired difference (RL mean minus baseline), with a 95% bootstrap interval that
  resamples tasks (10,000 resamples, fixed seed), so the interval reflects how few
  tasks there are, not just seed noise;
* the suspected-guess rate (correct value answers with no successful query).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import episode_metrics  # noqa: E402
from toolwright_rl import EpisodeRecord  # noqa: E402

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261022


class NotComparable(ValueError):
    pass


def load_run(path: Path) -> dict[str, Any]:
    info = json.loads((path / "run.json").read_text(encoding="utf-8"))
    rows = []
    for line in (path / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        rows.append(episode_metrics(EpisodeRecord.from_dict(json.loads(line)["record"])))
    expected = len(info["tasks"]) * len(info["config"]["langs"])
    if len(rows) != expected:
        raise NotComparable(f"{path}: {len(rows)} of {expected} episodes; the run is unfinished")
    return {"path": path, "info": info, "rows": rows}


def check_comparable(runs: list[dict[str, Any]], allow_unaudited: bool) -> bool:
    """Raise if the runs cannot share a table. Return whether the table is reportable."""
    first = runs[0]["info"]
    for run in runs:
        info = run["info"]
        if info["config"]["side"] != "eval":
            raise NotComparable(f"{run['path']}: evaluated on '{info['config']['side']}', not eval")
        for key in ("split_eval_sha256", "tasks"):
            if info[key] != first[key]:
                raise NotComparable(f"{run['path']}: {key} differs from {runs[0]['path']}")
        if info["config"]["langs"] != first["config"]["langs"]:
            raise NotComparable(f"{run['path']}: languages differ")
    audited = all(r["info"]["verifier_audit_status"] == "audited" for r in runs)
    if not audited and not allow_unaudited:
        raise NotComparable("a run used an unaudited verifier; pass --allow-unaudited to draft")
    return audited


def _rate(rows: list[dict[str, Any]], key: str = "success") -> float:
    return sum(1 for r in rows if r[key]) / len(rows) if rows else float("nan")


def _per_task(rows: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    return {(r["task_id"], r["lang"]): float(r["success"]) for r in rows}


def paired_bootstrap(
    baseline: dict[tuple[str, str], float], rl_seeds: list[dict[tuple[str, str], float]]
) -> tuple[float, float, float]:
    """Mean difference and 95% interval, resampling tasks (both languages travel together)."""
    tasks = sorted({task for task, _ in baseline})
    by_task: dict[str, list[float]] = defaultdict(list)
    for key, base in baseline.items():
        rl = statistics.fmean(seed[key] for seed in rl_seeds)
        by_task[key[0]].append(rl - base)
    point = statistics.fmean(d for diffs in by_task.values() for d in diffs)
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [d for t in rng.choices(tasks, k=len(tasks)) for d in by_task[t]]
        means.append(statistics.fmean(sample))
    means.sort()
    return point, means[int(0.025 * len(means))], means[int(0.975 * len(means)) - 1]


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_table(baseline: dict[str, Any], rl_runs: list[dict[str, Any]], reportable: bool) -> str:
    groups: list[tuple[str, Any]] = [("All", lambda r: True)]
    langs = baseline["info"]["config"]["langs"]
    groups += [(f"Language: {lang}", lambda r, lang=lang: r["lang"] == lang) for lang in langs]
    levels = sorted({r["difficulty_tag"] for r in baseline["rows"]})
    groups += [(f"Difficulty {lv}", lambda r, lv=lv: r["difficulty_tag"] == lv) for lv in levels]

    n_seeds = len(rl_runs)
    lines = []
    if not reportable:
        lines += [
            "> **NOT REPORTABLE.** At least one run used a verifier that has not passed the "
            "hand audit. This table is a draft.",
            "",
        ]
    lines += [
        f"| Slice | Episodes | Baseline | RL ({n_seeds} seed{'' if n_seeds == 1 else 's'}, "
        "mean ± std) "
        "| Difference (95% CI, paired bootstrap over tasks) |",
        "|---|---|---|---|---|",
    ]
    for name, keep in groups:
        base_rows = [r for r in baseline["rows"] if keep(r)]
        rl_rows = [[r for r in run["rows"] if keep(r)] for run in rl_runs]
        rl_rates = [_rate(rows) for rows in rl_rows]
        spread = statistics.stdev(rl_rates) if n_seeds > 1 else float("nan")
        point, low, high = paired_bootstrap(_per_task(base_rows), [_per_task(r) for r in rl_rows])
        rl_cell = _pct(statistics.fmean(rl_rates)) + (
            f" ± {100 * spread:.1f}" if n_seeds > 1 else " (one seed: no spread)"
        )
        lines.append(
            f"| {name} | {len(base_rows)} | {_pct(_rate(base_rows))} | {rl_cell} | "
            f"{100 * point:+.1f} pts [{100 * low:+.1f}, {100 * high:+.1f}] |"
        )

    guess_base = _rate(baseline["rows"], "suspected_guess")
    guess_rl = statistics.fmean(_rate(run["rows"], "suspected_guess") for run in rl_runs)
    info = baseline["info"]
    lines += [
        "",
        f"Suspected-guess rate (correct value answer, no successful query): baseline "
        f"{_pct(guess_base)}, RL {_pct(guess_rl)}.",
        "",
        f"Split `{info['config']['split']}` (eval set sha256 `{info['split_eval_sha256'][:16]}`), "
        f"{len(info['tasks'])} tasks x {len(info['config']['langs'])} languages. "
        f"Verifier {info['verifier_version']} ({info['verifier_audit_status']}).",
        "",
        "Runs:",
        f"- baseline: `{baseline['path'].name}` ({info['config']['model']}, prompt "
        f"`{info['config']['prompt']}`, device {info['resolved_device']})",
    ]
    for run in rl_runs:
        cfg = run["info"]["config"]
        lines.append(
            f"- RL: `{run['path'].name}` (adapter `{cfg['adapter']}`, prompt `{cfg['prompt']}`, "
            f"device {run['info']['resolved_device']})"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the baseline-vs-RL results table.")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--rl", required=True, nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--allow-unaudited", action="store_true")
    args = parser.parse_args(argv)

    baseline = load_run(args.baseline)
    rl_runs = [load_run(p) for p in args.rl]
    if baseline["info"]["config"]["adapter"] is not None:
        raise NotComparable("the baseline run has an adapter; it must be the untrained model")
    if any(r["info"]["config"]["model"] != baseline["info"]["config"]["model"] for r in rl_runs):
        raise NotComparable("baseline and RL must share a base model")
    reportable = check_comparable([baseline, *rl_runs], args.allow_unaudited)
    table = build_table(baseline, rl_runs, reportable)
    if args.out:
        args.out.write_text(table, encoding="utf-8")
        print(f"wrote {args.out}")
    print(table)


if __name__ == "__main__":
    main()
