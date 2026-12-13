"""Every training config is valid, and the GPU smoke config measures the real run's shape."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from toolwright_rl import RewardConfig, load_split

CONFIGS = Path(__file__).resolve().parent.parent / "training" / "configs"
FILES = sorted(CONFIGS.glob("*.yaml"))


def load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_there_are_configs() -> None:
    assert {f.name for f in FILES} >= {
        "smoke-tiny-cpu.yaml",
        "smoke-mac-0.5b.yaml",
        "smoke-gpu-1.5b.yaml",
        "grpo-1.5b-outcome.yaml",
    }


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_config_is_valid(path: Path) -> None:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(cfg) == {"run_name", "seed", "model", "lora", "env", "rollout", "grpo", "training"}
    assert cfg["run_name"] == path.stem or path.stem.startswith("grpo-")
    grpo = cfg["grpo"]
    generation_batch = grpo["per_device_train_batch_size"] * grpo["gradient_accumulation_steps"]
    assert generation_batch % grpo["num_generations"] == 0, "groups must not be split"
    load_split(cfg["env"]["split"])
    RewardConfig(**cfg["env"]["reward"]).check_success_dominates(cfg["env"]["turn_cap"])
    assert cfg["lora"]["dropout"] == 0.0, "dropout would make sampling differ from scoring"


def test_run_names_are_unique() -> None:
    names = [yaml.safe_load(f.read_text())["run_name"] for f in FILES]
    assert len(names) == len(set(names))


def test_gpu_smoke_differs_from_the_real_run_only_in_length_and_name() -> None:
    real, smoke = load("grpo-1.5b-outcome.yaml"), load("smoke-gpu-1.5b.yaml")
    for cfg in (real, smoke):
        cfg.pop("run_name")
        cfg["grpo"].pop("max_steps")
        cfg["training"].pop("save_steps")
    assert real == smoke


def test_phase_4_run_is_pure_outcome_on_the_planned_model() -> None:
    cfg = load("grpo-1.5b-outcome.yaml")
    assert cfg["model"]["id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg["model"]["revision"]  # pinned
    assert set(cfg["env"]["reward"].values()) == {0.0}
    assert cfg["grpo"]["num_generations"] in range(8, 17)  # G = 8-16 per CLAUDE.md
    assert cfg["env"]["turn_cap"] == 8
