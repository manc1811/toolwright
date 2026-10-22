# Run configs

Every training run is one YAML file in this directory, committed before the run starts.
No config file, no run. Each run also gets one line in `docs/runs.md`. A config is the
run's record, so it is never edited after the run starts: a change is a new file.

| File | Purpose | Reportable |
|---|---|---|
| `smoke-tiny-cpu.yaml` | Proves the loop runs (tiny random model, CPU, 2 steps). Used by `tests/test_grpo_smoke.py` | No |
| `smoke-mac-0.5b.yaml` | A few real steps with Qwen2.5-0.5B on Apple MPS | No |
| `grpo-1.5b-outcome.yaml` | Phase 4: first real run, pure outcome reward, on the GPU server | Only once the verifier is audited |

Seeds for the 3-seed rigor pass are separate files (`...-seed1.yaml`, `...-seed2.yaml`)
that differ from the seed-0 file only in `run_name` and `seed`.
