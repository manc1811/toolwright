"""End-to-end smoke test of GRPO training: run, interrupt, resume. CPU, tiny random model.

Proves the loop runs (rollout, reward, loss, logging, checkpoint, resume), not that
anything is learned: the tiny model has random weights, so every reward is 0.
Needs the [train] extra and the tiny model in the Hugging Face cache; skipped otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

pytest.importorskip("trl")

from training.grpo import main

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "training" / "configs" / "smoke-tiny-cpu.yaml"


@pytest.fixture
def config(tmp_path: Path) -> Path:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg["training"]["output_root"] = str(tmp_path / "runs")
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_training_refuses_an_unaudited_verifier(config: Path) -> None:
    with pytest.raises(SystemExit, match="hand audit"):
        main(["--config", str(config)])


def test_run_interrupt_and_resume(config: Path, tmp_path: Path) -> None:
    try:
        main(["--config", str(config), "--allow-unaudited-verifier", "--stop-after-steps", "1"])
    except OSError as exc:  # pragma: no cover - model not cached
        pytest.skip(f"tiny model unavailable: {exc}")
    run = tmp_path / "runs" / "smoke-tiny-cpu"

    assert (run / "checkpoints" / "checkpoint-1").is_dir()
    assert not (run / "final_adapter").exists()  # stopped early: not a finished run
    info = json.loads((run / "run_info.json").read_text())
    assert info["reportable"] is False
    assert info["verifier_audit_status"] == "unaudited"

    episodes = read_jsonl(run / "episodes.jsonl")
    assert len(episodes) == 2  # one step = 1 task x G=2
    first, second = (e["record"] for e in episodes)
    # The G rollouts of a group share a task and a language.
    assert (first["task_id"], first["lang"]) == (second["task_id"], second["lang"])
    assert all(e["record"]["split"] == "train" for e in episodes)

    main(["--config", str(config), "--allow-unaudited-verifier", "--resume"])
    assert (run / "checkpoints" / "checkpoint-2").is_dir()
    assert (run / "final_adapter" / "adapter_config.json").is_file()

    metrics = read_jsonl(run / "metrics.jsonl")
    steps_with_loss = {m["step"] for m in metrics if "loss" in m}
    assert steps_with_loss == {1, 2}
    assert any("kl" in m for m in metrics)  # beta > 0: the KL term is computed and logged
    rollout_rows = [m for m in metrics if "rollout/success_rate" in m]
    # Rollouts are labelled with the optimizer step they feed, the same as its loss.
    assert {m["step"] for m in rollout_rows} == {1, 2}
    assert {e["step"] for e in read_jsonl(run / "episodes.jsonl")} == {1, 2}
    assert all(m["reportable"] == 0.0 for m in rollout_rows)
    assert len(read_jsonl(run / "episodes.jsonl")) == 4
    assert list((run / "transcripts").glob("*.md"))


def test_resume_refuses_a_changed_config(config: Path, tmp_path: Path) -> None:
    try:
        main(["--config", str(config), "--allow-unaudited-verifier", "--stop-after-steps", "1"])
    except OSError as exc:  # pragma: no cover
        pytest.skip(f"tiny model unavailable: {exc}")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["grpo"]["learning_rate"] = 2e-4
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="config differs"):
        main(["--config", str(config), "--allow-unaudited-verifier", "--resume"])
