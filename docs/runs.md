# Runs

One line per training or evaluation run: config file, wandb URL, seed, model revision, env and task-suite version, GPU, hours, cost, and one sentence on why it was run.
No number may appear in any document unless it traces to a row here.

Rows marked **not reportable** are development runs: they check the pipeline and must
never be quoted as results.

| Run | Date | Config | wandb | Seed | Model revision | Env version | GPU | Hours | Cost | Purpose |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-v0.1-dev-eval-qwen2.5-1.5b-fewshot-mps` | 2026-10-22 | `scripts/evaluate.py --prompt fewshot --side eval` (greedy; full config in [`results/.../run.json`](../results/baseline-v0.1-dev-eval-qwen2.5-1.5b-fewshot-mps/run.json)) | none | n/a (greedy) | `989aa79` | env 0.0.1 at `68476e2`, verifier 0.2.0 **unaudited**, split `v0.1-dev` | Apple M2 MPS, bf16 (no GPU) | 1.25 | $0 | Pilot prompted baseline on the 20 eval tasks x EN/JA: **14/40 (35%)**, EN 8/20, JA 6/20, 95% Wilson interval 22-50%. **Not reportable**: Mac MPS not the GPU build, unaudited verifier, 20 tasks, untuned prompt |
| `smoke-mac-0.5b` | 2026-10-22 | [`training/configs/smoke-mac-0.5b.yaml`](../training/configs/smoke-mac-0.5b.yaml) | none | 0 | `7ae5576` (Qwen2.5-0.5B-Instruct) | env 0.0.1 at `5776a5a` (docs uncommitted), verifier 0.2.0 **unaudited**, split `v0.1-dev` | Apple M2 MPS, fp32 (no GPU) | 0.11 | $0 | GRPO smoke test on a real model: 3 steps, 155 / 91 / 108 s per step, KL computed, checkpoints and final adapter written. All 12 episodes scored 0 (81-94% malformed replies), so no learning signal. **Not reportable** (run with `--allow-unaudited-verifier`) |
