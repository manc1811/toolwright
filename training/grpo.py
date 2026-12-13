"""GRPO training against Toolwright: TRL's GRPOTrainer with LoRA and the multi-turn rollout.

    uv run python -m training.grpo --config training/configs/grpo-1.5b-outcome.yaml
    uv run python -m training.grpo --config training/configs/grpo-1.5b-outcome.yaml --resume
    uv run python -m training.grpo --config ... --max-hours 40     # stop cleanly in time

Everything about a run is in its YAML config, which is the run's record: there are no
command-line overrides for training settings. The run directory, ``runs/<run_name>/``,
holds:

    config.json        the config as run (a resumed run must match it exactly)
    run_info.json      versions, git commit, device, verifier status, reportable or not
    metrics.jsonl      TRL's training logs (loss, KL, reward, ...) and rollout metrics
    episodes.jsonl     the full audit record of every training episode
    transcripts/       rendered episodes every ``transcript_every`` steps, for hacking review
    checkpoints/       TRL checkpoints (LoRA adapter plus optimizer and scheduler state)
    final_adapter/     the LoRA adapter, written only when the run reaches max_steps

Rules this script enforces:

* It trains only on the train side of a frozen split, and checks no eval task got in.
* It refuses to train against a verifier that has not passed the hand audit, unless
  ``--allow-unaudited-verifier`` is given. Such a run is stamped ``reportable: false``
  in run_info.json and in every metrics row, and its numbers must never be reported.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {"run_name", "seed", "model", "lora", "env", "rollout", "grpo", "training"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"{path}: missing sections {sorted(missing)}")
    return dict(config)


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip()


def rollout_metrics(
    records: list[Any], extras: list[dict[str, Any]], group_size: int
) -> dict[str, float]:
    """Per-batch rollout health, logged next to TRL's own metrics.

    ``zero_signal_group_rate`` is the share of groups whose G rewards are all equal. Such
    a group has zero advantage and teaches nothing; if it stays near 1 the tasks are too
    hard or too easy for the policy (the 30-60% band in the plan exists for this).
    """
    from eval.metrics import episode_metrics

    rows = [episode_metrics(r) for r in records]
    n = max(1, len(rows))
    groups = [records[i : i + group_size] for i in range(0, len(records), group_size)]
    zero_signal = sum(1 for g in groups if len({round(r.reward_total, 9) for r in g}) == 1)
    turns = sum(r["turns"] for r in rows)
    return {
        "rollout/success_rate": sum(r["success"] for r in rows) / n,
        "rollout/suspected_guess_rate": sum(r["suspected_guess"] for r in rows) / n,
        "rollout/zero_signal_group_rate": zero_signal / max(1, len(groups)),
        "rollout/mean_turns": turns / n,
        "rollout/parse_error_rate": sum(r["parse_errors"] for r in rows) / max(1, turns),
        "rollout/truncated_rate": sum(e["truncated"] for e in extras) / n,
        "rollout/mean_reward": sum(r.reward_total for r in records) / n,
        "rollout/mean_model_tokens": sum(e["model_tokens"] for e in extras) / n,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GRPO training against Toolwright.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    parser.add_argument(
        "--allow-unaudited-verifier",
        action="store_true",
        help="train against a verifier that has not passed the hand audit; the run is "
        "then marked not reportable",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="stop cleanly (with a checkpoint) after this many hours; continue with --resume",
    )
    parser.add_argument(
        "--stop-after-steps",
        type=int,
        default=None,
        help="stop cleanly (with a checkpoint) after this many steps in this session",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    import torch
    import transformers
    import trl
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl.trainer.grpo_config import GRPOConfig
    from trl.trainer.grpo_trainer import GRPOTrainer

    import toolwright_rl
    from toolwright_rl import RewardConfig, render_episode
    from toolwright_rl.envs.sql import verifier
    from training.rollout import RolloutConfig, ToolwrightRollout, task_prompt, toolwright_reward
    from training.tracking import RunTracker

    audited = verifier.AUDIT_STATUS == "audited"
    if not audited and not args.allow_unaudited_verifier:
        raise SystemExit(
            f"The verifier ({verifier.VERIFIER_VERSION}) is '{verifier.AUDIT_STATUS}'. "
            "Training against it is not allowed until the 100-episode hand audit is done. "
            "For a smoke test only, pass --allow-unaudited-verifier (the run is then marked "
            "not reportable)."
        )
    reportable = audited

    transformers.set_seed(cfg["seed"])
    root = ROOT / cfg["training"].get("output_root", "runs")
    run_dir = root / cfg["run_name"]
    tracker = RunTracker(
        cfg["run_name"],
        cfg,
        root=root,
        use_wandb=bool(cfg["training"].get("wandb", False)),
        resume=args.resume,
    )

    split = toolwright_rl.load_split(cfg["env"]["split"])
    eval_ids = {t.task_id for t in split.eval}
    train_tasks = list(split.train)
    assert not eval_ids & {t.task_id for t in train_tasks}
    langs = list(cfg["env"].get("langs", ["en", "ja"]))
    dataset = Dataset.from_list(
        [{"prompt": task_prompt(t.task_id, lang)} for t in train_tasks for lang in langs]
    )

    device = cfg["training"].get("device", "auto")
    model_cfg = cfg["model"]
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        model_cfg.get("dtype", "bfloat16")
    ]
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["id"], revision=model_cfg.get("revision"))
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["id"], revision=model_cfg.get("revision"), dtype=dtype
    )
    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora.get("dropout", 0.0),
        target_modules=lora["target_modules"],
        task_type="CAUSAL_LM",
    )

    grpo = dict(cfg["grpo"])
    rollout_cfg = cfg["rollout"]
    training_cfg = cfg["training"]
    trainer_args = GRPOConfig(
        output_dir=str(run_dir / "checkpoints"),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        temperature=rollout_cfg.get("temperature", 1.0),
        top_p=rollout_cfg.get("top_p", 1.0),
        max_completion_length=rollout_cfg["max_episode_tokens"],
        logging_steps=training_cfg.get("logging_steps", 1),
        save_steps=training_cfg.get("save_steps", 25),
        save_total_limit=training_cfg.get("save_total_limit", 3),
        report_to=["wandb"] if training_cfg.get("wandb") else "none",
        use_cpu=device == "cpu",
        **grpo,
    )

    transcript_every = int(training_cfg.get("transcript_every", 10))
    episodes_file = run_dir / "episodes.jsonl"
    state: dict[str, Any] = {"trainer": None, "last_transcript_step": -1}

    def on_batch(records: list[Any], extras: list[dict[str, Any]], trainer: Any) -> None:
        # Rollouts are generated before the optimizer step they feed, while global_step
        # still holds the previous step: label them with the step they train.
        step = int(trainer.state.global_step) + 1 if trainer is not None else 0
        with episodes_file.open("a", encoding="utf-8") as handle:
            for record, extra in zip(records, extras, strict=True):
                row = {"step": step, "rollout": extra, "record": record.to_dict()}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        metrics = rollout_metrics(records, extras, int(grpo["num_generations"]))
        tracker.log({**metrics, "reportable": float(reportable)}, step=step)
        if step % transcript_every == 0 and step != state["last_transcript_step"]:
            state["last_transcript_step"] = step
            for label, pick in (("success", True), ("failure", False)):
                chosen = next((r for r in records if r.success is pick), None)
                if chosen is not None:
                    tracker.save_transcript(
                        f"step{step:05d}-{label}-{chosen.task_id}-{chosen.lang}",
                        render_episode(chosen, auditor=True),
                    )

    reward = RewardConfig(**cfg["env"].get("reward", {}))
    rollout = ToolwrightRollout(
        train_tasks,
        tokenizer,
        RolloutConfig(
            turn_cap=cfg["env"].get("turn_cap", 8),
            max_new_tokens=rollout_cfg["max_new_tokens"],
            max_episode_tokens=rollout_cfg["max_episode_tokens"],
            reward=reward,
        ),
        on_batch=on_batch,
    )

    class TrackerCallback(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            logs = kwargs.get("logs") or {}
            numeric = {k: float(v) for k, v in logs.items() if isinstance(v, int | float)}
            if numeric:
                tracker.log(numeric, step=int(state.global_step))

    class StopCallback(TrainerCallback):
        """Stop at a checkpoint when this session's time or step allowance runs out."""

        def __init__(self) -> None:
            self.started = time.time()
            self.first_step: int | None = None

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if self.first_step is None:
                self.first_step = int(state.global_step) - 1
            steps = int(state.global_step) - self.first_step
            hours = (time.time() - self.started) / 3600
            out_of_steps = (
                args_cli.stop_after_steps is not None and steps >= args_cli.stop_after_steps
            )
            out_of_time = args_cli.max_hours is not None and hours >= args_cli.max_hours
            if out_of_steps or out_of_time:
                control.should_save = True
                control.should_training_stop = True

    args_cli = args
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[toolwright_reward],
        args=trainer_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        rollout_func=rollout,
        callbacks=[TrackerCallback(), StopCallback()],
    )
    state["trainer"] = trainer

    info_file = run_dir / "run_info.json"
    if not args.resume:
        info_file.write_text(
            json.dumps(
                {
                    "reportable": reportable,
                    "verifier_version": verifier.VERIFIER_VERSION,
                    "verifier_audit_status": verifier.AUDIT_STATUS,
                    "split": cfg["env"]["split"],
                    "split_train_sha256": split.train_sha256,
                    "split_eval_sha256": split.eval_sha256,
                    "train_tasks": len(train_tasks),
                    "train_task_mix": dict(Counter(t.difficulty_tag for t in train_tasks)),
                    "device": str(trainer.accelerator.device),
                    "git_commit": _git("rev-parse", "HEAD"),
                    "git_dirty": _git("status", "--porcelain") != "",
                    "env_version": toolwright_rl.__version__,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__,
                    "trl": trl.__version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "wandb_url": tracker.url,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    try:
        trainer.train(resume_from_checkpoint=True if args.resume else None)
        if trainer.state.global_step >= trainer_args.max_steps:
            trainer.save_model(str(run_dir / "final_adapter"))
        else:
            print(
                f"stopped at step {trainer.state.global_step} of {trainer_args.max_steps}; "
                "continue with --resume"
            )
    finally:
        rollout.close()
        tracker.finish()
    print(f"done: {run_dir}")


if __name__ == "__main__":
    main()
