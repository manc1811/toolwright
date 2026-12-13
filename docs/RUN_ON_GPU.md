# Running on the GPU server

How to take Toolwright from "built and tested on the Mac" to the reported baseline-vs-RL
table on a Linux NVIDIA GPU. Written 2026-10-22. Everything here was run on the Mac
(Apple M2, 8 GB, MPS) except where it says **not verified** or **TODO**.

## Before you start: two gates only you can clear

1. **The 100-episode hand audit of the verifier.** Until it is done, the verifier is
   marked `unaudited` and `training/grpo.py` refuses to train. You can override that
   with `--allow-unaudited-verifier`, but the run is then stamped `reportable: false` in
   `run_info.json` and in every metrics row, and `scripts/results_table.py` stamps its
   table NOT REPORTABLE. Use the override for the smoke test and for shakedown runs,
   never for numbers you will publish.
2. **A native reading of the Japanese questions.** They were machine-drafted.

Also decide, before the first run whose numbers you will keep, the open items in
`docs/decisions.md`: O-5 (held-out schema), and the 300+ task suite. The split used here,
`v0.1-dev`, has 20 eval tasks: fine for shaking down the pipeline, far too few for a
reported result (one task is 2.5 points).

## TODO for you (cannot be checked from the Mac)

- [ ] GPU model and memory. The configs assume one 24 GB card.
- [ ] NVIDIA driver version, and whether it supports the CUDA build of torch 2.13.0
      that `uv.lock` resolves on Linux (check with the command in step 2).
- [ ] Internet access from the server to PyPI and Hugging Face, and any proxy settings
      (`HTTPS_PROXY`, `HF_ENDPOINT`, pip/uv index settings).
- [ ] How long one job may run (the `--max-hours` value below).
- [ ] Whether logs and LoRA adapters can be copied off the server (decision O-12).

## 1. Get the code onto the server

```bash
git clone https://github.com/manc1811/toolwright.git && cd toolwright
# or copy the repository directory; the git history matters (runs record the commit)
```

## 2. Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is not installed
uv sync --locked --extra dev --extra train
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and your GPU's name. If it prints `False`, the CUDA
build of torch does not match the driver: **TODO**, not verified from the Mac.

The `[gpu]` extra (vLLM) is not needed: every script uses plain transformers generation,
which is the path tested on the Mac. A vLLM rollout backend is not implemented (see
"Known limits").

## 3. Download the models (pinned revisions)

```bash
uv run python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
snapshot_download("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
EOF
```

## 4. Check the install (no GPU work, about 5-10 minutes)

```bash
uv run ruff check . && uv run mypy && uv run pytest -q
```

All tests must pass. `tests/test_grpo_smoke.py` runs two real GRPO steps on CPU with a
tiny random model, including an interrupt and a resume.

## 5. Measure one real step first (about 10-30 minutes)

```bash
uv run python -m training.grpo --config training/configs/smoke-gpu-1.5b.yaml --allow-unaudited-verifier &
watch -n 5 nvidia-smi        # note the peak memory
```

`smoke-gpu-1.5b.yaml` is the Phase 4 config at full size (1.5B, 8 rollouts per task,
32 episodes per step) for 2 steps; a test checks it differs from the real config only
in name and length. When it finishes:

```bash
grep -h '"step_time"\|"train_runtime"' runs/smoke-gpu-1.5b/metrics.jsonl
```

(`step_time` is seconds per optimizer step and `train_runtime` the whole session, both
as TRL logs them; checked on the Mac run below.)

Record seconds per step and peak memory in `docs/runs.md`. Full run time is roughly
seconds per step x 300.

**What was measured on the Mac** (2026-10-22, `smoke-mac-0.5b.yaml`, Qwen2.5-0.5B on
MPS, 4 episodes per step, turn cap 4): 3 steps in 6.4 minutes, 155, 91 and 108 seconds
per step. Every reward was 0 (the 0.5B model wrote malformed calls 81-94% of the time),
so this proves the loop runs on a real model and tokenizer, not that it learns. It says
little about GPU speed.

**Expected memory and time on the GPU: not measured.** The estimates, and why:

| | Estimate | Basis |
|---|---|---|
| Memory | Fits in 24 GB | One bf16 copy of the 1.5B model (3.1 GB, measured on the Mac) plus LoRA state; no vLLM copy. The largest activation is the logits tensor, which is why the micro-batch is 2 with 16 accumulation steps. From `docs/research/training-stack.md` section 3.2, an estimate |
| Time per step | 1.5-2.5 minutes | My arithmetic, not a measurement: 32 episodes generated together, up to 8 turns of up to 256 tokens each, plus the training pass. The 1.5B model generated 12 tokens/s for one sequence on the Mac; a GPU with batching is far faster, but by how much is exactly what step 5 measures |
| Full Phase 4 run (300 steps) | 8-12 hours | The line above x 300 |

If it does not fit: lower `per_device_train_batch_size` to 1 and double
`gradient_accumulation_steps` (same 32 episodes per step), or lower `max_episode_tokens`.
Each change is a new config file.

## 6. The prompted baseline (reported numbers come from the GPU, not the Mac)

```bash
uv run python scripts/evaluate.py \
  --run-name baseline-v0.1-dev-eval-qwen2.5-1.5b-fewshot-gpu \
  --model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --prompt fewshot --side eval
```

Output: `results/<run-name>/` with `run.json`, `episodes.jsonl`, `metrics.json`. On the
Mac the same command took about 1-6 minutes per episode under memory pressure; expect
seconds on a GPU. The run resumes if interrupted: re-run the same command.

Plan gate (Phase 3): the baseline must land between 30% and 60% on the eval split. If
it does not, the task mix changes **now**, a new split is frozen, and the baseline is
re-run, before any RL comparison. Never after.

## 7. The GRPO run

```bash
uv run python -m training.grpo --config training/configs/grpo-1.5b-outcome.yaml --max-hours 40
```

(`--allow-unaudited-verifier` only if the audit is not done, and then it is not a result.)

- `--max-hours` stops cleanly at a checkpoint before your window ends. Pick it from the
  TODO above, leaving time for evaluation.
- Checkpoints every 10 steps (`save_steps`), keeping the last 3.
- If the job stops for any reason, continue with the identical command plus `--resume`.
  A resumed run must have the identical config; the script refuses otherwise.
- `final_adapter/` is written only when the run reaches `max_steps` (300).

What lands in `runs/grpo-1.5b-outcome-seed0/`:

| Path | What |
|---|---|
| `config.json` | the config as run |
| `run_info.json` | versions, git commit, device, verifier status, `reportable` |
| `metrics.jsonl` | TRL's logs (loss, reward, KL, ...) and rollout metrics, per step |
| `episodes.jsonl` | the full audit record of every training episode |
| `transcripts/` | one success and one failure, rendered, every 10 steps |
| `checkpoints/checkpoint-N/` | LoRA adapter plus optimizer state |
| `final_adapter/` | the trained adapter |

### What to watch while it runs

| Metric (`metrics.jsonl`) | Healthy | Worry |
|---|---|---|
| `rollout/success_rate` | Rising | This is **train-set** success. It is a diagnostic. Never report it |
| `rollout/zero_signal_group_rate` (TRL logs the same as `frac_reward_zero_std`) | Well below 1 | Near 1: every group all-right or all-wrong, so no gradient. Tasks too hard or too easy. On the Mac 0.5B smoke run it was 1.0 at every step |
| `rollout/suspected_guess_rate` | Near 0, flat | Rising: the model is learning to guess small numbers (known vulnerability KV-1). Read transcripts |
| `kl` | Small, slowly rising | Spiking: the policy is running away from the base model |
| `rollout/parse_error_rate` | Falling | Rising: format collapse |
| `rollout/truncated_rate` | Near 0 | Rising: episodes hitting the 4,096-token budget |
| `completions/clipped_ratio` (TRL) | Near 0 | Rising: final replies hitting the 256-token turn limit |

Read `transcripts/` every time you check in. **If you see the model getting reward
without doing the task, copy the transcript into `docs/gallery/` at once** (render it
with `toolwright_rl.render_episode(record, auditor=True)` from `episodes.jsonl`). Those
episodes are the most valuable artifact of the project and the easiest to lose.

## 8. Evaluate the trained model

Same harness, same eval split, with the adapter. Run it with both prompts: the trained
model may do better without the few-shot examples it was not trained with.

```bash
for P in fewshot plain; do
uv run python scripts/evaluate.py \
  --run-name rl-grpo-1.5b-outcome-seed0-$P \
  --model Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --adapter runs/grpo-1.5b-outcome-seed0/final_adapter --prompt $P --side eval
done
```

Decide which prompt you report for RL **before** looking at the numbers, and report the
other as well.

## 9. Three seeds

```bash
for S in 1 2; do
  sed -e "s/seed0/seed$S/" -e "s/^seed: 0/seed: $S/" training/configs/grpo-1.5b-outcome.yaml \
    > training/configs/grpo-1.5b-outcome-seed$S.yaml
done
git add training/configs && git commit -m "Seed 1 and 2 configs for the Phase 4 recipe"
```

Then steps 7 and 8 for each seed. Configs are committed before the runs start.

## 10. The table

```bash
uv run python scripts/results_table.py \
  --baseline results/baseline-v0.1-dev-eval-qwen2.5-1.5b-fewshot-gpu \
  --rl results/rl-grpo-1.5b-outcome-seed{0,1,2}-fewshot \
  --out docs/results_table.md
```

The script refuses runs that are not comparable: a different eval set, a different base
model, an unfinished run, a train-side evaluation, an adapter on the baseline, or an
unaudited verifier (unless `--allow-unaudited`, which stamps the table). It reports
baseline, RL mean ± std over seeds, and the paired difference with a 95% bootstrap
interval over tasks, overall and by language and difficulty, plus the suspected-guess
rate. If the interval includes zero, the honest reading is "no detectable effect".

## 11. Record and bring back

- One line per run in `docs/runs.md` (config, date, GPU, hours, commit, wandb URL if any).
- Copy `results/` (small) back into the repository and commit it.
- `runs/` is large and git-ignored. Keep at least `config.json`, `run_info.json`,
  `metrics.jsonl`, `transcripts/` and `final_adapter/` of every reported run.
  `episodes.jsonl` holds everything needed to re-check any reward.

## Known limits

- **Not run on a GPU yet.** Everything above step 5 is verified only on the Mac (CPU and
  MPS). The CUDA code path is the same transformers code, but has never executed.
- **No vLLM backend.** Rollouts use transformers `generate`. A vLLM backend would be
  much faster but would need a separate, tested implementation; until then the `[gpu]`
  extra is unused.
- **Single GPU only.** Multi-GPU was never tried.
- **Floating-point differences.** Greedy decoding is repeatable on the same hardware and
  software, but MPS and CUDA numbers will differ token for token. All reported numbers
  must come from one GPU model, as `docs/costs.md` says.
- **wandb** is off in every config. To use it, set `training.wandb: true` in a new config
  and `wandb login` on the server.
