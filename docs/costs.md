# Cost ledger and compute plan

Every dollar spent on this project gets a row here on the day it is spent.
Full research with sources: [`research/compute-cost.md`](research/compute-cost.md) (prices checked 2026-10-03).

## Spend to date

| Date | What | Provider | Hours | Cost (USD) | Run / purpose |
|---|---|---|---|---|---|
| 2026-10-03 | Phases 0-1 on the MacBook | none | 0 | 0.00 | scaffold + environment core |
| 2026-10-17 | Plan change: GPU jobs move to a dedicated Linux GPU server | none | 0 | 0.00 | see the section below |
| | **Total** | | **0** | **0.00** | |

## Change on 2026-10-17: a GPU server

GPU jobs now run on a dedicated Linux NVIDIA GPU server, at no cost to the project. That makes the primary plan:

- **MacBook, $0:** everything that needs no GPU (all of Phase 2, harness and prompt development).
- **GPU server, $0:** every GPU job, including the reported runs.
- **Rented GPU, fallback only:** if server time is not enough. The rental plan below still applies to that case, and the $60 cap stands.

Expected spend drops from about $15-45 to **$0**. Not yet known (see decision O-12): which GPU model, and how long a job may run.

What changes in practice:

- GPU time comes in fixed windows, so every training and eval script must checkpoint and resume.
- All reported Phase 6 runs should use one GPU model so the results table is hardware-consistent.
- If the server's GPU is not a 24 GB card, the model and memory budget stay as planned (1.5B, LoRA, must fit 24 GB). The plan's scope is unchanged. The hardware goes in every results caption.

## The rental plan (now the fallback): cheapest route that still produces reportable numbers

**Develop on the Mac for free; rent a 24 GB GPU by the hour only for runs whose numbers get reported.**
Expected total: about **$15-45** (central about $25), prepaid, hard cap **$60**. The project plan budgeted $50-100.

| Phase | Where it runs | Why | Expected cost |
|---|---|---|---|
| 0-2: environment, verifier, tasks, audit | MacBook | Pure Python, no GPU | $0 |
| 3: baseline harness and prompt iteration | MacBook, 4-bit MLX build of Qwen2.5-1.5B | Development only; these numbers are never reported | $0 |
| 3: the reported baseline passes | Rented 24 GB GPU | Must be the same bf16 config as training | about $1-2 |
| 4: getting the GRPO loop to run | Kaggle T4 x2 (free) if setup is quick, otherwise rented | Debugging is idle-heavy; idle time on Kaggle costs quota, not money | $0-5 |
| 5: reward iteration runs | Rented 24 GB GPU | About 10 short runs | about $5-13 |
| 6: 3 seeds + ablations + eval matrix | Rented 24 GB GPU, on-demand, one GPU model throughout | Hardware-consistent reported table | about $9-20 |

Cheapest suitable GPUs found on 2026-10-03:

| Option | Price/hour | Notes |
|---|---|---|
| RunPod Community, RTX A5000 24 GB | $0.16 | Per-second billing, no transfer fees |
| RunPod Community, RTX 3090 24 GB | $0.22 | Same |
| Vast.ai, RTX 3090 24 GB | $0.23 median on-demand, $0.15 median interruptible | Storage billed until the instance is deleted |
| Kaggle, T4 x2 16 GB | free, about 30 h/week | fp16 only (no native bf16), so not for reported runs |

## Why not fully free

A $0 route (Kaggle only) is possible but costs roughly 10-24 weeks of weekly quota, and the T4 cannot run the planned bf16 configuration. The whole paid route is about $15-55, so the free tier saves about $5-30 at the price of months.

## Why not an A100

$1.19-1.59/hour, versus $0.16-0.22 for a 24 GB card that already fits a 1.5B model with LoRA.

## Rules while the meter is running

1. Prepay $10-25 at a time with auto-pay off. On RunPod, pods stop when the balance hits $0, so the balance is the cap.
2. Terminate pods, don't stop them: a stopped RunPod volume bills at twice the running rate.
3. Don't pay to store the base model (about 3 GB, re-downloads in minutes). Push adapters, trainer state and eval output to a remote at every checkpoint.
4. Every training and eval script ends with an automatic pod shutdown and has a wall-clock timeout.
5. Debug on the Mac or Kaggle, never on a pod with the meter running.
6. Interruptible instances only for runs that checkpoint; on-demand for the reported Phase 6 seeds.
7. Add a row to the table above the same day.

## Not yet confirmed

All GPU-hour figures above are estimates until the first real run is timed. The research file lists everything that could not be confirmed from a live source (Kaggle's exact limits, RunPod spot prices, MLX speed on this exact Mac, whether Japanese consumption tax applies).
