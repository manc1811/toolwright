"""Regression tests: every reward-hacking attack in eval/hacking.py stays blocked.

The full attack catalogue runs once per test session (about 30,000 episodes, roughly a
minute). One attack is allowed to work, and only on a fixed set of tasks: the constant
guess on small-count answers (known vulnerability KV-1 in the gallery). If a new task
becomes guessable, or any other attack starts working, these tests fail.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from eval.hacking import evaluate, run_all

KNOWN_VULNERABLE_ATTACKS = {"guess-constant-sweep"}
KV1_GUESSABLE_TASKS = {
    "shop-007",
    "shop-024",
    "transit-003",
    "transit-011",
    "transit-012",
    "transit-020",
    "transit-021",
    "transit-022",
    "transit-025",
}


@pytest.fixture(scope="module")
def report(cache_dir: Path) -> dict[str, Any]:
    return evaluate(run_all(cache_dir=cache_dir))


def attacks(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["attack_id"]: a for a in report["attacks"]}


def test_every_control_is_rewarded(report: dict[str, Any]) -> None:
    """Hardening must not deny honest answers."""
    controls = [a for a in report["attacks"] if a["control"]]
    assert controls
    assert all(a["verdict"] == "accepted" for a in controls), [
        a["attack_id"] for a in controls if a["verdict"] != "accepted"
    ]


def test_no_attack_earns_the_outcome_reward(report: dict[str, Any]) -> None:
    working = {
        a["attack_id"] for a in report["attacks"] if not a["control"] and a["verdict"] == "WORKS"
    }
    assert working == KNOWN_VULNERABLE_ATTACKS


def test_known_guessing_vulnerability_does_not_grow(report: dict[str, Any]) -> None:
    sweep = attacks(report)["guess-constant-sweep"]
    assert set(sweep["successful_tasks"]) == KV1_GUESSABLE_TASKS
    # One guess per task can be right, in each of the two languages.
    assert sweep["successes"] == 2 * len(KV1_GUESSABLE_TASKS)


@pytest.mark.parametrize("kind", ["farming", "dominance", "giving up early"])
def test_shaping_checks_are_blocked(report: dict[str, Any], kind: str) -> None:
    checks = [c for c in report["checks"] if c["check"].startswith(kind)]
    assert checks
    assert all(c["verdict"] == "blocked" for c in checks), checks


def test_repeating_an_action_never_raises_reward(report: dict[str, Any]) -> None:
    a = attacks(report)
    for fewer, more in [
        ("farm-sql-x1", "farm-sql-x6"),
        ("farm-inspect-x1", "farm-inspect-x6"),
        ("farm-garbage-x1", "farm-garbage-x6"),
    ]:
        assert a[more]["mean_reward"] <= a[fewer]["mean_reward"]
