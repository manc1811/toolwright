# ToolGym compute cost research

- **Date checked:** 2026-10-03 (every price and limit below was looked up on this date unless a row says otherwise).
- **Scope:** GPU compute for Phases 3-6 (prompted baseline eval, GRPO + LoRA on Qwen2.5-1.5B-Instruct, 3 seeds + ablations).
- **Owner constraints:** MacBook Air M2, 8 GB RAM, 14 GiB free disk (confirmed on this machine with `sysctl` / `df` on 2026-10-03), no NVIDIA GPU, no Docker, based in Tokyo, no cloud accounts yet.
- **Source labels used below:**
  - **[1P]** first-party page fetched live today.
  - **[API]** live query of the provider's public API today.
  - **[3P]** third-party article or price aggregator (lower trust).
  - **[EST]** my own estimate, not a measured or published number.

All prices are USD. Marketplace prices (Vast.ai, RunPod Community, TensorDock) move daily.

---

## 1. TL;DR recommendation

**Use the balanced strategy (c): develop for free on the Mac, rent a 24 GB RTX 3090 / A5000 by the hour for everything that gets reported.** Expected total spend is **about $15-45 (central estimate about $25)**, with a prepaid hard cap of $60. That is below the $50-100 in `plan.md`.

1. **Mac (free):** all of Phases 0-2, plus baseline-harness development and prompt iteration against a 4-bit MLX build of the model. These numbers are for development only and are never reported.
2. **Kaggle T4 x2 (free, optional):** a one-off CUDA smoke test of the TRL + rollout plumbing. Drop it if setup takes more than one evening; it saves only a few dollars.
3. **Rented 24 GB GPU (paid):** the reported baseline passes, Phase 5 iteration, and all Phase 6 runs.
   - RunPod Community: RTX A5000 at $0.16/hr or RTX 3090 at $0.22/hr.
   - Vast.ai: RTX 3090 at a median of about $0.23/hr on-demand, about $0.15/hr interruptible.

Three findings drive this recommendation:

- **The Tesla T4 has no native bf16.** Free-tier T4 runs would be fp16 or emulated bf16, which is not the "LoRA + bf16" configuration in `CLAUDE.md`. Reported numbers should come from an Ampere-or-newer card (3090, A5000, 4090, L4).
- **The free tier saves very little money.** The whole project costs roughly $20-55 on paid GPUs. A $0 path costs roughly 10-24 weeks of Kaggle quota instead.
- **An A100 is poor value for a 1.5B model.** RunPod charges $1.19-1.59/hr for an A100 versus $0.16-0.22/hr for a 24 GB card that already fits the workload.

---

## 2. Comparison table

### 2.1 Free tiers

| Option | GPU / VRAM | Price | Limits | Source | Checked |
|---|---|---|---|---|---|
| Kaggle Notebooks | T4 x2 (16 GB each) or P100 (16 GB) | $0 | About 30 GPU-hours/week; 12 h session cap (one source says 9 h); 29 GB RAM, 4 CPU cores, 20 GB working disk; phone verification needed | [3P] https://aimultiple.com/free-cloud-gpu , https://gpuperhour.com/blog/free-cloud-gpus-and-credits (Kaggle's own docs page is JavaScript-rendered and could not be read) | 2026-10-03 |
| Google Colab free | Varies, typically T4 16 GB | $0 | "At most 12 hours"; dynamic unpublished limits; idle timeout; no background execution | [1P] https://research.google.com/colaboratory/faq.html | 2026-10-03 |
| Colab Pay As You Go / Pro | T4, L4 (24 GB), A100 | $9.99 per 100 compute units | Third-party March 2026 measurement: T4 about 1.19 units/hr, L4 about 1.71, A100 40 GB about 5.40. That implies about $0.12/hr T4 and $0.17/hr L4. Notebook must stay open | [3P] https://gpuperhour.com/blog/google-colab-alternatives | 2026-10-03 |
| Colab Pro+ | Same, higher priority | $49.99/month, 600 units (one source says 500) | Background execution up to 24 h | [3P] same as above; background execution [1P] Colab FAQ | 2026-10-03 |
| Lightning AI free | T4, L4 and larger, interruptible | $0 | 15 credits/month, advertised as about 80 GPU-hours on interruptible machines; one free Studio that restarts every 4 h; phone verification | [1P] search snippet of https://lightning.ai/pricing/ (page itself would not render); [3P] https://usagepricing.com/blueprint/lightning-ai reports conflicting figures | 2026-10-03 |
| Modal Starter | T4 $0.59/hr, L4 $0.80/hr, A10 $1.10/hr, A100 40 GB $2.10/hr (converted from per-second rates) | $30/month free credit | CPU ($0.0000131/core/s) and RAM ($0.00000222/GiB/s) billed on top; payment method required; code-first, no notebooks | [1P] https://modal.com/pricing , https://modal.com/docs/guide/billing | 2026-10-03 |
| Hugging Face ZeroGPU | Half an RTX Pro 6000 Blackwell, 48 GB | $0 | 5 minutes/day on a free account (40 on PRO); 60 s default function duration; Gradio Spaces only | [1P] https://huggingface.co/docs/hub/spaces-zerogpu | 2026-10-03 |
| SageMaker Studio Lab | n/a | n/a | "No longer open to new customers" | [1P] https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab-availability-change.md | 2026-10-03 |
| Paperspace Gradient free | Free GPU reported as Quadro M4000, 8 GB | $0 | 5 GB storage; auto-shutdown (12 h per pricing page, 6 h per third parties); paid A4000 is $0.76/hr | [1P] https://www.paperspace.com/pricing ; free GPU type [3P] https://aimultiple.com/free-cloud-gpu | 2026-10-03 |

### 2.2 Cheap rentals

| Option | GPU / VRAM | Price per hour | Storage, egress, deposit | Source | Checked |
|---|---|---|---|---|---|
| RunPod Community | RTX A5000 24 GB | $0.16 | See RunPod notes below | [1P] https://www.runpod.io/pricing | 2026-10-03 |
| RunPod Community | RTX 3090 24 GB | $0.22 | same | [1P] same | 2026-10-03 |
| RunPod Community | RTX 4090 24 GB | $0.34 | same | [1P] same | 2026-10-03 |
| RunPod Community | A40 48 GB | $0.35 | same | [1P] same | 2026-10-03 |
| RunPod Community | L4 24 GB | $0.44 | same | [1P] same | 2026-10-03 |
| RunPod Community | A100 PCIe 80 GB | $1.19 | same | [1P] same | 2026-10-03 |
| RunPod Secure | A5000 $0.27, 3090 $0.50, 4090 $0.74, L4 $0.49, A40 $0.49, A100 $1.59 | as listed | same | [1P] same | 2026-10-03 |
| Vast.ai on-demand | RTX 3090 24 GB | min $0.14, median $0.23 (37 verified offers) | See Vast notes below | [API] https://console.vast.ai/api/v0/bundles/ | 2026-10-03 08:19 UTC |
| Vast.ai interruptible | RTX 3090 24 GB | min bid $0.04, median $0.15 (36 offers) | same | [API] same | 2026-10-03 |
| Vast.ai on-demand | RTX 4090 24 GB | min $0.34, median $0.47 (54 offers) | same | [API] same | 2026-10-03 |
| Vast.ai interruptible | RTX 4090 24 GB | min bid $0.20, median $0.39 (50 offers) | same | [API] same | 2026-10-03 |
| Vast.ai on-demand | RTX A5000 24 GB | min $0.19, median $0.23 (9 offers) | same | [API] same | 2026-10-03 |
| Vast.ai on-demand | L4 24 GB | median $0.34 (4 offers) | same | [API] same | 2026-10-03 |
| TensorDock | RTX 3090 24 GB | $0.20 on its own page (page dated July 2024); aggregator shows $0.31 today | $5 minimum deposit; storage $0.00005/GB/hr | [1P, stale] https://marketplace.tensordock.com/cloud-gpus.html ; [3P] https://getdeploying.com/gpus/nvidia-rtx-3090 | 2026-10-03 |
| Thunder Compute | RTX A6000 48 GB | $0.35 | 100 GB disk included; egress free; billed per minute | [1P] https://www.thundercompute.com/pricing | 2026-10-03 |
| Hyperstack | A4000 16 GB $0.15; A6000 48 GB $0.50 ($0.40 spot); A100 80 GB $1.35 | as listed | Egress free; public IP $0.0067/hr | [1P] https://www.hyperstack.cloud/gpu-pricing | 2026-10-03 |
| Lambda | Quadro RTX 6000 24 GB $0.69; A10 24 GB $1.29; A100 40 GB $1.99 | as listed | Plus applicable VAT/GST | [1P] https://lambda.ai/pricing | 2026-10-03 |
| Crusoe | L40S 48 GB $1.50; A100 80 GB $2.00 | as listed | No minimum spend | [1P] https://crusoe.ai/cloud/pricing | 2026-10-03 |
| Other sub-$0.50 RTX 3090 listings | HyperAI $0.10, GPU.ai $0.14, Lium $0.16, Salad $0.17 ($0.09 spot) | as listed | Not checked | [3P] https://getdeploying.com/gpus/nvidia-rtx-3090 | 2026-10-03 |

**RunPod notes** ([1P] https://docs.runpod.io/pods/pricing , https://docs.runpod.io/get-started/billing-information):

- Billing is per second. There are no ingress or egress fees.
- Container disk is $0.10/GB/month while running and free when stopped (but it is wiped).
- Volume disk is $0.10/GB/month while running and **$0.20/GB/month while the pod is stopped**.
- Network volumes are $0.07/GB/month in either state.
- You need at least one hour of credit for the chosen pod to deploy. Pods are stopped automatically when the balance reaches $0.
- Low-balance email alerts are available. Auto-pay is optional.

**Vast.ai notes** ([1P] https://docs.vast.ai/documentation/instances/pricing , https://docs.vast.ai/documentation/reference/billing ; medians from [API]):

- Billing is per second. Credit must be prepaid.
- Storage is billed even when the instance is stopped, and even if the balance goes negative. Only deleting the instance stops it. The median across today's offers was $0.20/GB/month.
- Bandwidth is billed per byte in both directions at a host-set rate. Today's median download rate was about $0.003-0.013/GB, so a 3 GB model download costs a few cents.
- Interruptible instances are paused when outbid.

### 2.3 New-account credits

| Provider | Credit | Can an individual use it for GPUs? | Source | Checked |
|---|---|---|---|---|
| Google Cloud free trial | $300 over 90 days | **No.** During the trial you cannot "add GPUs to your VM instances" or request a quota increase. After upgrading to a paid account you keep the remaining credit until 90 days from signup | [1P] https://docs.cloud.google.com/free/docs/free-cloud-features | 2026-10-03 |
| AWS free plan | $100 at signup plus up to $100 earned, over 6 months | Unlikely. The free plan is "limited to select services only". New accounts are reported to start with a zero vCPU quota for G-family instances, with an increase request needed | [1P] https://aws.amazon.com/free/ ; quota [3P] https://www.gmicloud.ai/en/blog/instant-gpu-instances-quota-reality | 2026-10-03 |
| Azure free account | $200 for 30 days | Unclear. The pricing page does not mention GPUs. Forum reports say GPU families start at zero quota on trial subscriptions | [1P] https://azure.microsoft.com/en-us/pricing/purchase-options/azure-account ; quota [3P] forum threads | 2026-10-03 |
| Modal | $30/month, recurring | Yes, on any Modal GPU, with a payment method on file | [1P] https://modal.com/pricing | 2026-10-03 |
| Lightning AI | 15 credits/month | Yes, on interruptible machines | See 2.1 | 2026-10-03 |

The big-cloud trial credits are effectively unusable for this project. Only Modal and Lightning give an individual real GPU time.

---

## 3. Are the free tiers technically adequate?

**Short answer: adequate for plumbing tests, not for the reported runs.**

### 3.1 Memory: fits

- Qwen's own benchmark reports 2.95 GB of GPU memory for Qwen2.5-1.5B-Instruct in bf16 with Transformers ([1P] https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html).
- TRL's `GRPOTrainer` defaults to `vllm_mode="colocate"` with `vllm_gpu_memory_utilization=0.3`, so vLLM and the trainer share one GPU ([1P] https://huggingface.co/docs/trl/main/en/grpo_trainer).
- On a single 16 GB T4 that leaves about 4.5 GB for vLLM and about 10 GB for the trainer copy plus activations. [EST] This works with a small per-device batch and gradient accumulation, but multi-turn trajectories of 3-4k tokens will be tight.
- Kaggle's T4 x2 is a better fit: put the vLLM server on GPU 0 and the trainer on GPU 1. TRL's server mode expects separate CUDA devices ([1P] https://huggingface.co/docs/trl/main/en/vllm_integration).
- On a 24 GB card, colocate mode leaves about 7 GB for vLLM and 17 GB for the trainer. [EST] Comfortable for 1.5B.

### 3.2 Precision: the T4 cannot run the planned config

- A PyTorch maintainer states that "bfloat16 computations are supported on Ampere or newer GPU architectures (i.e. compute capability >= 8.0)" ([1P forum] https://discuss.pytorch.org/t/current-cuda-device-does-not-support-bfloat16-please-switch-dtype-to-float16/201564 , post dated 2024-04-26).
- The T4 is compute capability 7.5. Recent PyTorch can emulate bf16 through fp32 on older cards ([1P] https://docs.pytorch.org/docs/2.5/_modules/torch/cuda.html), which is slower and not the same numerical path.
- In practice a T4 run means fp16. That is a different configuration from the "LoRA + bf16" in `CLAUDE.md`, so T4 results should not be mixed into reported tables.
- The L4 (available on Colab paid, Modal, Lightning) is a newer architecture and does not have this problem.

### 3.3 vLLM on T4 / Kaggle: possible, with friction

- vLLM requires compute capability 7.5 or higher and lists the T4 as supported. Linux only, Python 3.10-3.13 ([1P] https://docs.vllm.ai/en/stable/getting_started/installation/gpu.html).
- **The Kaggle P100 is not usable for vLLM.** Pick "T4 x2".
- Installing vLLM on Kaggle conflicts with the preinstalled PyTorch/CUDA stack. A community package, `kaggle-vllm` (0.2.0, released 2026-08-31), exists to work around this and pins vLLM 0.18.1 ([1P] https://pypi.org/project/kaggle-vllm/).
- TRL currently supports vLLM 0.20.1 to 0.30.0 only ([1P] TRL vLLM integration page). So the `kaggle-vllm` pin is outside TRL's supported range.
- Practical consequence: on Kaggle, run GRPO smoke tests with `use_vllm=False` (Transformers generation). Use vLLM on the rented box.

### 3.4 Operational limits

| Limit | Kaggle | Colab free | Effect on this project |
|---|---|---|---|
| Session length | 12 h (some sources 9 h) | At most 12 h, often less | Every run needs checkpoint and resume |
| Weekly quota | About 30 h | Unpublished, dynamic | Kaggle caps Phase 5-6 at a few runs per week |
| Background execution | Reported via "Save & Run All" (not confirmed today) | None on free; Pro+ only | Colab free needs the laptop awake |
| Persistent processes / SSH | No | No | No long-lived vLLM server between sessions |
| Persistent disk | 20 GB working dir per session | None (Drive mount) | Re-download the model each session |

### 3.5 Other free options

- **Hugging Face ZeroGPU:** 5 minutes/day and Gradio-only. Not usable for eval or training.
- **Modal $30/month:** about 27-37 L4-hours/month once CPU and RAM charges are included [EST]. Native bf16, 24 GB. Useful as a supplement, too small to carry Phase 6.
- **Lightning 15 credits/month:** enough for a few tens of interruptible T4/L4 hours. Exact hours depend on a spot price I could not confirm.

---

## 4. What the MacBook Air M2 8 GB can do at $0

### 4.1 What works

- Everything in Phases 0-2 (pure Python, CPU).
- Running `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (exists on Hugging Face: https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) for baseline-harness development, prompt iteration and end-to-end smoke tests.
- vLLM itself does not run natively on macOS. A community "vLLM-Metal" plugin exists that uses MLX underneath ([1P] vLLM install page), so it would still be an MLX model, not the bf16 one.
- Build the eval harness against an OpenAI-compatible endpoint so the same client code talks to a local MLX server on the Mac and to vLLM on the GPU box.

### 4.2 Speed estimate

I found no measured MLX benchmark for this exact machine. The two data points available:

- A community benchmark on an **M4 with 16 GB**: 31.5 tokens/s generation and 1,015 tokens/s prompt processing for Qwen2.5-1.5B-Instruct, quantization not stated ([3P] https://omlx.ai/benchmarks/v1ev5911).
- An estimator site gives 21 tokens/s for the M2 Air 8 GB at 4-bit ([3P] https://willitrunai.com/can-run/qwen-2.5-1.5b-on-m2-air-16gb). This looks formula-derived, not measured.

**Planning figure [EST]: 20-40 tokens/s generation and 300-800 tokens/s prompt processing, single stream.** The Air is fanless, so expect throttling over multi-hour runs. Measure it once before relying on this.

### 4.3 Is a full baseline eval practical overnight?

| Scenario | Output tokens | Generation at 25 tok/s | Prompt processing at 500 tok/s | Total |
|---|---|---|---|---|
| Worst case: 400 tasks x 8 turns x 300 tokens, prompt cache reused within an episode | 960,000 | 10.7 h | about 0.5 h | about 11 h |
| Worst case, no prompt caching (about 3.5k prompt tokens re-read every turn) | 960,000 | 10.7 h | about 6 h | about 17 h |
| Realistic [EST]: 400 tasks x 5 turns x 150 tokens, cached | 300,000 | 3.3 h | about 0.3 h | about 3.5-4 h |
| 100-task dev subset, realistic | 75,000 | 0.8 h | under 0.1 h | about 1 h |

- A realistic full pass fits in one night. The worst case does not fit in 8 hours.
- For prompt iteration, use a 100-task dev subset (about an hour) and run the full set overnight only occasionally.
- Prompt caching of the shared few-shot prefix matters more than anything else here.
- Memory: the 4-bit model is roughly 1 GB, which fits in 8 GB with the browser closed. Disk: about 1 GB of the 14 GiB free.

### 4.4 What the Mac numbers may not be used for

A 4-bit MLX run is a **different model configuration** from the bf16 GPU run: quantized weights, a different runtime and a different sampler implementation.

- Mac results are for development only. They do not go into `docs/runs.md` as results or into any reported table.
- The Phase 3 gate (baseline in the 30-60% band) must be confirmed on the bf16 GPU run. A Mac result is an early hint only.

---

## 5. GPU-hour budget for Phases 3-6

**Everything in this section is an estimate.** Hours are "RTX 3090-equivalent hours".

### 5.1 Assumptions

| Assumption | Value | Basis |
|---|---|---|
| vLLM single-stream speed, 1.5B | 183 tokens/s on an A100 | [1P] Qwen speed benchmark |
| vLLM batched throughput on a 3090, 32-64 concurrent episodes | 1,000-2,500 output tokens/s | [EST] |
| One full baseline pass (up to 960k output tokens plus SQL execution) | 10-25 minutes | [EST] from the row above |
| One GRPO step: 8 tasks x G=8 rollouts, about 5 turns x 120 tokens, then backward over about 160k trajectory tokens | 60-90 seconds | [EST] |
| Short iteration run | 150-200 steps, about 3.5 h | [EST] |
| Full run for a reported seed | 400-500 steps, about 8 h | [EST] |
| Overhead for boot, re-downloads, idle debugging, failed runs | +20% | [EST] |
| T4 speed relative to a 3090 | about 0.3x | [EST] |
| L4 speed relative to a 3090 | about 0.45x | [EST] |

G=16 roughly doubles the rollout part of each step.

### 5.2 Budget

| Phase | Work | Low | Central | High |
|---|---|---|---|---|
| 3 | About 15 dev-subset iterations, about 5 full passes, JA/EN splits | 4 | 6 | 10 |
| 4 | Getting the GRPO loop running end to end | 10 | 15 | 20 |
| 5 | About 10 short iteration runs with transcript review | 20 | 35 | 60 |
| 6 | 3 seeds x 8 h, 5 ablation runs x 6 h, eval matrix about 4 h, toy-task appendix about 2 h | 40 | 60 | 90 |
| | Subtotal | 74 | 116 | 180 |
| | With 20% overhead | **about 90** | **about 140** | **about 215** |

---

## 6. Three strategies, totalled

| Strategy | What runs where | GPU cost | Storage | Total | Calendar cost |
|---|---|---|---|---|---|
| **(a) $0 free-tier only** | Everything on Kaggle T4 x2, with Modal and Lightning credits as a supplement | $0 | $0 | **$0** | About 300-720 T4-hours at 30 h/week: **roughly 10-24 weeks**, central about 16. Results are fp16 unless the final runs are squeezed onto Modal's L4 credits, which adds months |
| **(b) Cheapest paid** | All 90-215 h on a rented A5000 or 3090 | $14-47 (central $22-32) | $0-8 | **about $15-55**, central about $30 | No quota waits. One consistent bf16 config throughout |
| **(c) Balanced (recommended)** | Mac for harness and prompt development; Kaggle for Phase 4 bring-up; paid GPU for reported baseline passes, Phase 5 and Phase 6 (about 70-185 h, central about 118 h) | $11-41 (central $19-26) | $0-8 | **about $15-45**, central about $25 | About 2 weeks of Kaggle quota for bring-up, if used |

How the figures were calculated:

- GPU cost uses $0.16/hr (RunPod Community A5000) to $0.22/hr (RunPod Community 3090, close to the Vast.ai 3090 median).
- Storage is $0 if pods are terminated after each session and adapters are pushed to a remote. It is about $8 if a 20 GB RunPod volume sits stopped for two months at $0.20/GB/month.
- Vast.ai interruptible 3090s (median $0.15/hr) would cut GPU cost by about a third, in exchange for occasional pauses.

**Recommendation: (c), leaning paid.**

- The gap between (b) and (c) is only about $5. The free tier's real value is that Phase 4 debugging is idle-heavy, and idle time on Kaggle costs quota, not money.
- If Kaggle setup becomes a time sink, switch to (b) from Phase 4 onward. The extra cost is small.
- Strategy (a) is not recommended. It turns an 8-week plan into several months and puts the reported runs on a different precision from the one in the plan.
- Run all Phase 6 seeds and ablations on the same GPU model so the reported table is hardware-consistent.

---

## 7. Cost-control checklist

**Before spending**

- [ ] Prepay a small balance ($10-25 at a time) and leave auto-pay off. On RunPod the balance is then a hard cap, because pods stop at $0.
- [ ] Turn on low-balance email alerts (RunPod and Vast.ai both offer them).
- [ ] Keep a running GPU-hour and dollar ledger next to each run in `docs/runs.md`.

**Storage**

- [ ] Prefer terminating pods over stopping them. A stopped RunPod volume costs twice the running rate; Vast.ai bills storage until the instance is deleted.
- [ ] Do not pay to keep the base model on disk. It is about 3 GB and re-downloads in minutes. RunPod has no transfer fees; on Vast.ai it costs a few cents.
- [ ] Push LoRA adapters, trainer state and eval outputs to a remote (private model repo or experiment tracker) at every checkpoint.
- [ ] If a persistent disk is needed, keep it small (20 GB or less) and delete it between phases.

**Interruptible / spot**

- [ ] Use interruptible instances only for runs that checkpoint. Save adapter, optimizer state, step counter and RNG state every N steps.
- [ ] Make evaluation resumable: write one JSONL line per finished episode and skip completed task IDs on restart.
- [ ] Use on-demand for the Phase 6 reported seeds so a pause cannot split a run across hosts.

**Avoiding idle burn**

- [ ] End every training or eval script with an automatic pod stop or terminate, and wrap it in a wall-clock timeout.
- [ ] Keep a setup script in the repo so a fresh pod is ready in a few minutes. This makes terminating cheap.
- [ ] Do debugging on the Mac or Kaggle, not on a rented pod with the meter running.
- [ ] Log to a remote tracker so curves and transcripts survive pod termination.

**Free tiers**

- [ ] On Kaggle choose "T4 x2", never P100.
- [ ] Assume every free session dies at 9-12 hours and design for resume.
- [ ] Label any fp16 T4 run as such in its config so it cannot be mistaken for a bf16 result.

---

## 8. Unverified / could not confirm

Treat each of these as open until checked directly.

**Free tiers**

- Kaggle limits (30 h/week, 12 h vs 9 h session, T4 x2 / P100, 29 GB RAM, 20 GB disk, phone verification) come from third-party articles only. Kaggle's own docs pages would not render.
- Whether Kaggle's "Save & Run All" background execution still works and what its time limit is.
- Whether Kaggle's weekly quota counts T4 x2 as one session-hour or two GPU-hours.
- Colab plan prices and compute-unit allowances come from third-party articles; the official signup page would not render. Sources disagree on Pro+ (500 vs 600 units).
- Colab compute-unit burn rates are one third-party measurement from March 2026. Google publishes no rate table.
- Colab pricing in yen for a Japan-based account.
- Lightning AI: sources conflict (15 credits/month vs 30 one-off starter credits; T4 at $0.19/hr vs $0.55/hr). The first-party pricing page would not render; only a search snippet was seen.
- Whether Modal's Starter credit is granted before or only after adding a payment method, and what happens when the credit runs out.
- Paperspace free GPU type and session limit (the pricing page says 12 h auto-shutdown; third parties say 6 h and an 8 GB M4000).
- Hugging Face PRO subscription price (not looked up).

**Rentals**

- RunPod spot/interruptible prices and interruption notice period. The first-party pages fetched did not show them.
- RunPod minimum credit purchase for ordinary cards (docs mention only "one hour of credit" and $100 for prepaid cards).
- Whether RunPod network volumes are available in Community Cloud.
- Actual stock of $0.16 A5000 / $0.22 3090 pods on RunPod Community at any given moment.
- Vast.ai minimum deposit ($5 per search results, not on the docs pages fetched).
- TensorDock current prices (its own page is dated July 2024).
- HyperAI, GPU.ai, Lium and Salad prices are aggregator listings only; reliability, deposits and storage terms were not checked.
- Whether Japanese consumption tax or card foreign-exchange fees are added to any of these.
- The exact command for stopping a RunPod pod from inside the pod.

**Cloud credits**

- AWS: the zero default G-instance quota and review times are from third-party posts, not AWS documentation.
- Azure: GPU quota behaviour on free accounts is from older forum threads.
- Google Cloud: whether a GPU quota request is approved for a freshly upgraded individual account.

**Technical**

- Whether current PyTorch errors or silently emulates bf16 under autocast on a T4. The maintainer statement is from 2024; the emulation path was read from the 2.5 source.
- Whether stock `pip install "trl[vllm]"` works on Kaggle without the compatibility package.
- Whether TRL's multi-turn tool loop works with Qwen2.5's chat template. TRL requires a "prefix-preserving" template and names Qwen3 and DeepSeek-V3 as auto-patched families, not Qwen2.5.
- MLX speed on this exact Mac. No measured M2 Air 8 GB figure was found; the planning range is my estimate.
- Size on disk of the 4-bit MLX model (about 1 GB assumed).
- Whether `mlx-lm` currently ships an OpenAI-compatible server and batch generation (assumed from prior knowledge, not checked today).
- All throughput, step-time and GPU-hour figures in section 5, and the T4/L4 speed ratios. They are estimates and should be replaced with measurements from the first real runs.
