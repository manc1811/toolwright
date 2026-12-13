"""Transcript rendering, and the rule that the core stays free of heavyweight deps."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from policies import call, scripted

import toolwright_rl
from toolwright_rl import render_episode, run_episode

REPO = Path(__file__).resolve().parent.parent
HEAVY = ("torch", "transformers", "trl", "peft", "vllm", "accelerate", "wandb", "numpy")


def test_transcript_shows_what_the_model_saw_and_the_auditor_view(cache_dir: Path) -> None:
    with toolwright_rl.make("sql", cache_dir=cache_dir) as env:
        record = run_episode(
            env,
            "transit-016",
            scripted(
                [
                    call("inspect_schema", table="fares"),
                    "I forgot the format",
                    call("final_answer", answer="SELECT 230"),
                ]
            ),
            lang="ja",
        )
    text = render_episode(record)
    assert text.startswith("# Episode `transit-016` (ja): correct")
    for expected in (
        "北星鉄道で12,000メートル乗車したときの運賃は何円ですか。",
        "### Turn 1: model",
        "CREATE TABLE fares (",
        "### Turn 2: environment (`parse_error:no_block`)",
        "## Auditor view (never shown to the model)",
        "WHERE op.name_ja = '北星鉄道' AND 12000 BETWEEN f.min_m AND f.max_m",
        "- correct: **True** (match)",
        "rules applied: Q1-sql-executed, R1-multiset",
        "verifier `0.2.0` (unaudited)",
        "**Auditor verdict:** [ agree / FALSE-REWARD / FALSE-DENIAL / ambiguous ]",
    ):
        assert expected in text, expected
    # Model replies contain ``` fences; the transcript wraps them in longer fences.
    assert text.count("````") % 2 == 0

    policy_view = render_episode(record, auditor=False)
    assert "Auditor view" not in policy_view
    assert "BETWEEN f.min_m" not in policy_view


def test_transcript_of_a_turn_cap_episode(cache_dir: Path) -> None:
    with toolwright_rl.make("sql", cache_dir=cache_dir, turn_cap=2) as env:
        record = run_episode(env, "shop-001", scripted(["x", "y"]))
    text = render_episode(record)
    assert "no answer (turn cap)" in text
    assert "- ended by: turn_cap" in text


def test_core_import_pulls_in_no_heavyweight_package() -> None:
    """``import toolwright_rl`` in a fresh interpreter must not load any training-stack module."""
    code = (
        "import sys, toolwright_rl\n"
        f"heavy = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=REPO
    )
    assert out.stdout.strip() == ""


def test_env_core_never_imports_training_or_eval_code() -> None:
    offenders = []
    for path in (REPO / "toolwright_rl").rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                target = stripped.split()[1].split(".")[0]
                if target in ("training", "eval", *HEAVY):
                    offenders.append(f"{path.relative_to(REPO)}:{number}: {stripped}")
    assert not offenders


def test_declared_runtime_dependencies_are_only_pyyaml() -> None:
    import tomllib

    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert [dep.split(">")[0].split("=")[0].strip() for dep in project["dependencies"]] == [
        "PyYAML"
    ]
