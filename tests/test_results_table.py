"""The results-table builder: correct numbers, and refusal to mix incomparable runs.

Runs are produced by scripted policies against the real environment, in the same format
scripts/evaluate.py writes, so no model is needed.
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from policies import call, oracle, scripted

import toolwright_rl
from toolwright_rl.envs.sql import verifier

SPEC = importlib.util.spec_from_file_location(
    "results_table", Path(__file__).resolve().parent.parent / "scripts" / "results_table.py"
)
assert SPEC is not None
assert SPEC.loader is not None
results_table = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(results_table)

SPLIT = toolwright_rl.load_split("v0.1-dev")
TASKS = list(SPLIT.eval)[:6]


def make_run(
    root: Path,
    name: str,
    solves: Callable[[int, str], bool],
    cache_dir: Path,
    *,
    adapter: str | None = None,
    **overrides: Any,
) -> Path:
    path = root / name
    path.mkdir(parents=True)
    info: dict[str, Any] = {
        "config": {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "adapter": adapter,
            "prompt": "fewshot",
            "split": "v0.1-dev",
            "side": "eval",
            "langs": ["en", "ja"],
        },
        "resolved_device": "test",
        "split_eval_sha256": SPLIT.eval_sha256,
        "tasks": [t.task_id for t in TASKS],
        "verifier_version": verifier.VERIFIER_VERSION,
        "verifier_audit_status": verifier.AUDIT_STATUS,
    }
    for key, value in overrides.items():
        if key in info["config"]:
            info["config"][key] = value
        else:
            info[key] = value
    (path / "run.json").write_text(json.dumps(info))
    with (
        toolwright_rl.ToolwrightEnv(tasks=TASKS, cache_dir=cache_dir) as env,
        (path / "episodes.jsonl").open("w") as f,
    ):
        for index, task in enumerate(TASKS):
            for lang in ("en", "ja"):
                policy = (
                    oracle(task.gold_sql)
                    if solves(index, lang)
                    else scripted([call("final_answer", answer="wrong")])
                )
                record = toolwright_rl.run_episode(env, task, policy, lang=lang, split="eval")
                f.write(json.dumps({"record": record.to_dict()}) + "\n")
    return path


def test_table_numbers(tmp_path: Path, cache_dir: Path) -> None:
    base = make_run(tmp_path, "base", lambda i, _l: i < 2, cache_dir)  # 4 of 12
    rl = [
        make_run(tmp_path, f"rl{s}", lambda i, _l, s=s: i < 3 + s, cache_dir, adapter=f"a{s}")
        for s in range(3)
    ]  # 6/12, 8/12, 10/12
    out = tmp_path / "table.md"
    results_table.main(
        ["--baseline", str(base), "--rl", *map(str, rl), "--out", str(out), "--allow-unaudited"]
    )
    text = out.read_text()
    assert "NOT REPORTABLE" in text
    all_row = next(line for line in text.splitlines() if line.startswith("| All |"))
    assert "| 12 | 33.3% | 66.7% ± 16.7 |" in all_row
    assert "+33.3 pts" in all_row
    assert "Language: ja" in text
    assert "Difficulty" in text


def test_identical_runs_differ_by_exactly_zero(tmp_path: Path, cache_dir: Path) -> None:
    base = make_run(tmp_path, "base", lambda i, _l: i % 2 == 0, cache_dir)
    rl = make_run(tmp_path, "rl", lambda i, _l: i % 2 == 0, cache_dir, adapter="a")
    b, r = results_table.load_run(base), results_table.load_run(rl)
    assert results_table.paired_bootstrap(
        results_table._per_task(b["rows"]), [results_table._per_task(r["rows"])]
    ) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"side": "train"}, "not eval"),
        ({"split_eval_sha256": "0" * 64}, "split_eval_sha256 differs"),
        ({"model": "some/other-model"}, "share a base model"),
    ],
)
def test_incomparable_runs_are_refused(
    tmp_path: Path, cache_dir: Path, overrides: dict[str, Any], message: str
) -> None:
    base = make_run(tmp_path, "base", lambda i, _l: True, cache_dir)
    rl = make_run(tmp_path, "rl", lambda i, _l: True, cache_dir, adapter="a", **overrides)
    with pytest.raises(results_table.NotComparable, match=message):
        results_table.main(["--baseline", str(base), "--rl", str(rl), "--allow-unaudited"])


def test_unaudited_runs_need_an_explicit_flag(tmp_path: Path, cache_dir: Path) -> None:
    base = make_run(tmp_path, "base", lambda i, _l: True, cache_dir)
    rl = make_run(tmp_path, "rl", lambda i, _l: True, cache_dir, adapter="a")
    with pytest.raises(results_table.NotComparable, match="unaudited"):
        results_table.main(["--baseline", str(base), "--rl", str(rl)])


def test_unfinished_and_adapter_baselines_are_refused(tmp_path: Path, cache_dir: Path) -> None:
    base = make_run(tmp_path, "base", lambda i, _l: True, cache_dir)
    rl = make_run(tmp_path, "rl", lambda i, _l: True, cache_dir, adapter="a")
    lines = (rl / "episodes.jsonl").read_text().splitlines()
    (rl / "episodes.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(results_table.NotComparable, match="unfinished"):
        results_table.main(["--baseline", str(base), "--rl", str(rl), "--allow-unaudited"])
    trained = make_run(tmp_path, "trained", lambda i, _l: True, cache_dir, adapter="x")
    with pytest.raises(results_table.NotComparable, match="untrained model"):
        results_table.main(["--baseline", str(trained), "--rl", str(base), "--allow-unaudited"])
