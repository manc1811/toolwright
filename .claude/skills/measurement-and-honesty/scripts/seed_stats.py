#!/usr/bin/env python3
"""Emit a mean±std markdown table row from per-seed success counts.

Runs today: stdlib only, no project code required.

Usage:
    python3 seed_stats.py --label "GRPO best recipe (held-out)" 41/120 38/120 44/120

Each positional arg is one training seed's held-out result as SUCCESSES/TOTAL.
All seeds must be evaluated on the SAME frozen held-out set (same TOTAL).
Std is the sample standard deviation (ddof=1) across seeds — with 3 seeds
this is the honest spread number, not a population std.

Output (stdout), ready to paste into the baseline-vs-RL table:
    | GRPO best recipe (held-out) | 34.2% ± 2.5% | 41/120, 38/120, 44/120 | 3 |
"""
import argparse
import statistics
import sys


def parse_count(arg: str) -> tuple[int, int]:
    try:
        succ_s, total_s = arg.split("/")
        succ, total = int(succ_s), int(total_s)
    except ValueError:
        sys.exit(f"error: expected SUCCESSES/TOTAL (e.g. 41/120), got {arg!r}")
    if total <= 0 or succ < 0 or succ > total:
        sys.exit(f"error: invalid count {arg!r} (need 0 <= successes <= total, total > 0)")
    return succ, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="Row label, e.g. 'Prompted baseline' or 'GRPO seed sweep'")
    ap.add_argument("counts", nargs="+", metavar="S/T", help="Per-seed successes/total, e.g. 41/120")
    args = ap.parse_args()

    pairs = [parse_count(c) for c in args.counts]
    totals = {t for _, t in pairs}
    if len(totals) != 1:
        sys.exit(f"error: seeds evaluated on different totals {sorted(totals)} — "
                 "all seeds must run on the same frozen held-out set")

    rates = [100.0 * s / t for s, t in pairs]
    mean = statistics.mean(rates)
    std = statistics.stdev(rates) if len(rates) > 1 else 0.0

    raw = ", ".join(f"{s}/{t}" for s, t in pairs)
    if len(rates) == 1:
        print(f"| {args.label} | {mean:.1f}% (single seed — NOT the reporting bar) | {raw} | 1 |")
    else:
        print(f"| {args.label} | {mean:.1f}% ± {std:.1f}% | {raw} | {len(rates)} |")


if __name__ == "__main__":
    main()
