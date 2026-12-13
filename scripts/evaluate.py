"""Evaluate a model on a frozen split: the prompted baseline, and later the RL model.

Baseline (base model, few-shot prompt), on the eval side of v0.1-dev:

    uv run python scripts/evaluate.py --run-name baseline-qwen1.5b-mps \\
        --model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \\
        --prompt fewshot --side eval

RL model: the same command plus ``--adapter <checkpoint dir>``.

Writes results/<run-name>/:

    run.json        the full configuration, versions, git commit, device, split hash
    episodes.jsonl  one complete audit record per episode (appended as it finishes)
    metrics.json    success rate and breakdowns, recomputed from episodes.jsonl

The run is resumable: re-running the same command skips episodes already in
episodes.jsonl. A different configuration under the same run name is refused.
Success is the verifier's verdict only; total reward is recorded but never reported.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import toolwright_rl  # noqa: E402
from eval.metrics import episode_metrics, summarize  # noqa: E402
from eval.prompting import FEW_SHOT_TASKS, build_examples, with_examples  # noqa: E402
from toolwright_rl.envs.sql import verifier  # noqa: E402


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a model on a frozen Toolwright split.")
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument(
        "--revision", default=None, help="model commit hash; pin it for any reported run"
    )
    p.add_argument("--adapter", default=None, help="LoRA adapter directory (the RL model)")
    p.add_argument("--prompt", choices=["fewshot", "plain"], default="fewshot")
    p.add_argument("--split", default="v0.1-dev")
    p.add_argument("--side", choices=["eval", "train"], default="eval")
    p.add_argument("--tasks", nargs="*", default=None, help="restrict to these task IDs")
    p.add_argument("--langs", nargs="+", default=["en", "ja"])
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto")
    p.add_argument("--out-dir", default=str(ROOT / "results"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from eval.hf_model import HFChatPolicy

    split = toolwright_rl.load_split(args.split)  # refuses a drifted split
    side = split.eval if args.side == "eval" else split.train
    tasks = [t for t in side if args.tasks is None or t.task_id in args.tasks]
    if args.tasks is not None and len(tasks) != len(args.tasks):
        raise SystemExit(f"some --tasks are not on the {args.side} side of {args.split}")
    if args.prompt == "fewshot" and args.side == "train":
        overlap = sorted(set(FEW_SHOT_TASKS) & {t.task_id for t in tasks})
        if overlap:
            print(f"note: few-shot example tasks {overlap} are excluded from this train-side run")
            tasks = [t for t in tasks if t.task_id not in FEW_SHOT_TASKS]

    out = Path(args.out_dir) / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {
        key: getattr(args, key)
        for key in (
            "model", "revision", "adapter", "prompt", "split", "side", "tasks", "langs",
            "max_new_tokens", "temperature", "seed", "device", "dtype",
        )
    }  # fmt: skip
    run_file = out / "run.json"
    if run_file.exists():
        previous = json.loads(run_file.read_text(encoding="utf-8"))
        if previous["config"] != config:
            raise SystemExit(f"{run_file} has a different configuration; use a new --run-name")

    policy = HFChatPolicy(
        args.model,
        revision=args.revision,
        adapter=args.adapter,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
    )
    if not run_file.exists():
        import torch
        import transformers

        run_file.write_text(
            json.dumps(
                {
                    "config": config,
                    "resolved_device": policy.device,
                    "resolved_dtype": str(policy.dtype),
                    "split_eval_sha256": split.eval_sha256,
                    "split_train_sha256": split.train_sha256,
                    "tasks": [t.task_id for t in tasks],
                    "git_commit": _git("rev-parse", "HEAD"),
                    "git_dirty": _git("status", "--porcelain") != "",
                    "env_version": toolwright_rl.__version__,
                    "verifier_version": verifier.VERIFIER_VERSION,
                    "verifier_audit_status": verifier.AUDIT_STATUS,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    episodes_file = out / "episodes.jsonl"
    done: set[tuple[str, str]] = set()
    if episodes_file.exists():
        for line in episodes_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["record"]["task_id"], row["record"]["lang"]))

    with toolwright_rl.make("sql") as env:
        examples = {lang: build_examples(env, split, lang) for lang in args.langs}
        todo = [(t, lang) for t in tasks for lang in args.langs if (t.task_id, lang) not in done]
        print(f"{len(done)} episodes already done, {len(todo)} to run -> {out}")
        for index, (task, lang) in enumerate(todo, start=1):
            before = policy.stats.snapshot()

            def act(messages: list[dict[str, str]], lang: str = lang) -> str:
                if args.prompt == "fewshot":
                    messages = with_examples(messages, examples[lang])
                return policy(messages)

            record = toolwright_rl.run_episode(env, task, act, lang=lang, split=args.side)
            after = policy.stats.snapshot()
            generation = {
                k: round(after[k] - before[k], 2) for k in after if k != "max_prompt_tokens"
            }
            generation["max_prompt_tokens"] = after["max_prompt_tokens"]
            with episodes_file.open("a", encoding="utf-8") as handle:
                row = {"record": record.to_dict(), "generation": generation}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            m = episode_metrics(record)
            print(
                f"[{index}/{len(todo)}] {task.task_id} {lang} "
                f"{'OK ' if m['success'] else 'no '} turns={m['turns']} "
                f"parse_errors={m['parse_errors']} {generation['seconds']:.0f}s",
                flush=True,
            )

    rows = []
    for line in episodes_file.read_text(encoding="utf-8").splitlines():
        record = toolwright_rl.EpisodeRecord.from_dict(json.loads(line)["record"])
        rows.append(episode_metrics(record))
    metrics = summarize(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: metrics[k] for k in ("episodes", "successes", "success_rate")}))


if __name__ == "__main__":
    main()
