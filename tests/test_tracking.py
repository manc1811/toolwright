"""Run tracking writes locally every time and never silently skips wandb."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.tracking import RunTracker


def test_metrics_config_and_transcripts_are_written_locally(tmp_path: Path) -> None:
    tracker = RunTracker("run-001", {"seed": 1, "model": "x"}, root=tmp_path)
    tracker.log({"reward": 0.25}, step=1)
    tracker.log({"reward": 0.5, "kl": 0.01}, step=2)
    saved = tracker.save_transcript("step-2-shop-011", "# Episode\n")
    tracker.finish()

    run = tmp_path / "run-001"
    assert json.loads((run / "config.json").read_text()) == {"model": "x", "seed": 1}
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"], row["reward"]) for row in rows] == [(1, 0.25), (2, 0.5)]
    assert rows[1]["kl"] == 0.01
    assert saved.read_text() == "# Episode\n"
    assert tracker.url is None


def test_a_run_id_cannot_be_reused(tmp_path: Path) -> None:
    RunTracker("run-001", {}, root=tmp_path)
    with pytest.raises(FileExistsError):
        RunTracker("run-001", {}, root=tmp_path)


def test_asking_for_wandb_without_it_installed_fails_loudly(tmp_path: Path) -> None:
    try:
        import wandb  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="wandb is not installed"):
            RunTracker("run-002", {}, root=tmp_path, use_wandb=True)
    else:
        pytest.skip("wandb is installed in this environment")


def test_resume_appends_to_the_same_run(tmp_path: Path) -> None:
    config = {"lr": 1e-5, "seed": 0}
    first = RunTracker("run-a", config, root=tmp_path)
    first.log({"loss": 1.0}, step=1)
    again = RunTracker("run-a", config, root=tmp_path, resume=True)
    again.log({"loss": 0.5}, step=2)
    lines = (tmp_path / "run-a" / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2]


def test_resume_refuses_a_changed_config(tmp_path: Path) -> None:
    RunTracker("run-b", {"lr": 1e-5}, root=tmp_path)
    with pytest.raises(ValueError, match="config differs"):
        RunTracker("run-b", {"lr": 2e-5}, root=tmp_path, resume=True)
    with pytest.raises(FileNotFoundError):
        RunTracker("never-started", {"lr": 1e-5}, root=tmp_path, resume=True)
