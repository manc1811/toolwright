# Training-stack research: state of the tooling ToolGym depends on

**Date checked: 2026-10-03** (every URL below was fetched on this date unless stated otherwise).
Scope: the seven questions posed for the ToolGym plan (`CLAUDE.md`, `plan.md`). This document reports
findings; it does not change the plan. Where a finding conflicts with the plan or a skill file, it is
flagged as **PLAN IMPACT** and left for the owner to decide.

**Evidence labels**

- **[raw]** — I read the primary file verbatim (PyPI JSON API, raw GitHub file at a pinned tag, HF API,
  raw license text). Quotes are exact.
- **[summ]** — retrieved through a fetch tool that summarises the page with a small model. The substance
  is from the page, but quoted wording may not be character-exact. Re-read before citing publicly.
- **[est]** — my own arithmetic or inference from sources. Not a measurement.

---

## 0. Findings that affect the plan as written (read this first)

| # | Finding | Why it matters | Section |
|---|---|---|---|
| A | TRL **does** now support multi-turn tool/environment rollouts natively (`tools`, `environment_factory`), but its loop uses the model's **native chat-template tool-call format**, ends the episode when a turn contains no parsable tool call, and turns a **malformed tool call into plain text that silently ends the episode** — no error observation. | ToolGym's contract (strict JSON in a fenced block; malformed = error observation returned to the model; `final_answer` tool ends the episode) cannot be expressed through `environment_factory` unchanged. Either keep the contract and use the experimental `rollout_func`, or change the contract. Owner decision. | §1.3, §1.6 |
| B | TRL syncs LoRA to vLLM by **merging the adapter and pushing the full merged weights**, then unmerging. It does not hot-load an adapter. | `training/rollout.py`'s "policy LoRA weights synced to vLLM between updates" is already implemented inside TRL; a hand-rolled adapter-sync path would duplicate it. The architecture-contract's "known-weak point #2" still applies (staleness check), but the mechanism is TRL's. | §1.5 |
| C | `GRPOConfig.beta` defaults to **0.0** (no KL, no reference model) and `loss_type` defaults to **`"dapo"`**, not vanilla GRPO. | The plan says "KL penalty to reference model" and "TRL defaults first". Those two statements now disagree; and the from-scratch appendix must be validated against a stated `loss_type`, not "TRL GRPO" generically. | §1.2 |
| D | `rollout_func` and `environment_factory` are both marked experimental ("may change or be removed at any time without prior notice"); TRL went 0.29.1 → 1.14.1 between 2026-03-20 and 2026-09-29. | Pin `trl==1.14.1` exactly and record it; expect breakage on upgrade. | §1.1, §1.4 |
| E | vLLM publishes **Linux wheels only**; there is no macOS wheel. | A `[train]` extra that lists `vllm` unconditionally will not install on the M2 dev machine. `build-and-env` says `pip install -e ".[train,dev]"` on this Mac — that will fail unless `vllm` carries a `sys_platform == 'linux'` marker (the current `pyproject.toml` has no `[train]` extra yet, so nothing is broken today). | §7.1 |
| F | The name **ToolGym** is free on PyPI but already used: arXiv 2601.06328 **v1** was titled "ToolGym: an Open-world Tool-using Environment…" (renamed "C-World" in v2), with a live `ToolGym` Hugging Face org; plus two small GitHub repos named `toolgym`, one with an almost identical pitch. | Searchability and "is this the paper?" confusion. | §5 |
| G | Close prior art exists: TRL ships an official `examples/grpo_sql_agent`; `Chaoqi31/text2sql-agent-rl` is TRL GRPO + LoRA + colocated vLLM + agentic SQL tools on BIRD. | "GRPO on agentic text-to-SQL" is not novel by itself. The differentiators have to be the verifier rigor, the hacking gallery, seeds, and the strong baseline. | §6 |
| H | Spider and BIRD are **CC BY-SA 4.0**. Adapted questions (including Japanese translations) cannot be relicensed Apache/MIT. | The package can be Apache/MIT for code, but any adapted task files must ship as CC BY-SA 4.0 with attribution — a mixed-licence wheel — or be kept out of the wheel. | §4 |
| I | Qwen2.5-**3B**-Instruct is under the non-commercial Qwen Research License (confirmed). 1.5B is Apache-2.0. | The 3B stretch is usable for a research portfolio, but any released 3B adapter must carry the licence and a "Built with Qwen" notice. | §4.1 |

---

## 1. TRL `GRPOTrainer` today

### 1.1 Version

- Latest on PyPI: **`trl` 1.14.1**, uploaded 2026-09-29T13:28:02Z; Apache-2.0; `requires_python >=3.10`. [raw]
  https://pypi.org/pypi/trl/json
- Release cadence (PyPI upload times) [raw]: 0.29.1 on 2026-03-20; 1.5.0 on 2026-05-25; 1.7.0 on 2026-06-25;
  1.9.0 on 2026-07-21; 1.10.0 on 2026-08-13; 1.12.0 on 2026-08-26; 1.13.0 on 2026-09-10; 1.14.0 on 2026-09-25;
  1.14.1 on 2026-09-29. Roughly one minor release every two weeks.
- Extras [raw]: `deepspeed, harbor, kernels, liger, math-verify, openreward, peft, quality, quantization, test, vllm, vlm, dev`.
  Relevant pins: `peft>=0.13.0` (extra `peft`); `vllm<=0.30.0,>=0.20.0` (extra `vllm`); core `transformers>=4.56.2`, `accelerate>=1.4.0`.
- All quotes below are from the **v1.14.1 tag** of the repo, e.g.
  https://raw.githubusercontent.com/huggingface/trl/v1.14.1/docs/source/grpo_trainer.md (rendered: https://huggingface.co/docs/trl/main/en/grpo_trainer).

### 1.2 Current API surface relevant to ToolGym

`GRPOTrainer.__init__` accepts, among others, `model`, `reward_funcs`, `args: GRPOConfig`, `train_dataset`,
`peft_config`, `quantization_config`, `tools`, `rollout_func`, `environment_factory`. [raw]
https://raw.githubusercontent.com/huggingface/trl/v1.14.1/trl/trainer/grpo_trainer.py

`GRPOConfig` defaults read from source [raw]
(https://raw.githubusercontent.com/huggingface/trl/v1.14.1/trl/trainer/grpo_config.py):

| Parameter | Default | Note |
|---|---|---|
| `num_generations` | 8 | group size G |
| `max_completion_length` | 512 | in multi-turn this is the budget for the **whole episode** (see §1.3) |
| `beta` | **0.0** | "If `0.0` (default), the reference model is not loaded, reducing memory usage and improving training speed." DeepSeek-R1 used 0.001 per the same docstring. |
| `loss_type` | **`"dapo"`** | `"grpo"` is described as "Not recommended due to length bias" |
| `scale_rewards` | `"group"` | std-normalise within group; `"none"` is the Dr. GRPO recommendation |
| `epsilon` | 0.2 | |
| `learning_rate` | 1e-6 | |
| `use_vllm` / `vllm_mode` | `False` / `"colocate"` | |
| `vllm_gpu_memory_utilization` | 0.3 | colocate only |
| `vllm_enable_sleep_mode` | `False` | |
| `max_tool_calling_iterations` | `None` (no limit) | |
| `mask_truncated_completions` | `False` | |

**PLAN IMPACT (C).** "KL penalty to reference model" requires setting `beta > 0` explicitly. With a
`peft_config`, no second model copy is created for the reference: the trainer evaluates the reference
log-probs through the adapter mechanism (`use_adapter(model, adapter_name="ref" if "ref" in model.peft_config else None)`,
source lines ~2763–2779 [raw]). `sync_ref_model=True` is **not supported with PEFT** (explicit error message in source [raw]).

### 1.3 Multi-turn: yes, natively — with a specific shape

The docs now have an "Agent Training" section. Verbatim [raw]:

> "GRPO supports **agent training**: the model calls tools during generation and learns from the outcome.
> - A **tool** is a plain Python function (sync or async) exposed to the model. Use `tools` for stateless calls (a calculator, a web search).
> - An **environment** is the more general form: a stateful object built fresh per rollout, whose public methods are exposed as tools, plus a `reset` lifecycle hook and an optional `get_reward` that lets it own the reward. Use `environment_factory` when you need per-rollout state, a reset hook, or environment-owned reward."

> "Use `max_tool_calling_iterations` in the [`GRPOConfig`] to cap the number of tool-calling turns. By default there is no limit, and generation stops when the model produces a response turn with no tool calls."

> "You can also provide tools through `environment_factory`. In this mode, [`GRPOTrainer`] creates one environment instance per rollout and exposes the environment's public methods as tools."

> "`environment_factory` requires `transformers>=5.2.0`."

> "`reset` (required) is called when the rollout starts. It can return either `None` or a string. In GRPO, when it returns a string, that string is the user prompt."
> "`get_reward` (optional, sync or async) takes no argument and returns a `float` … It is called once per completed rollout and acts as a reward source."

> "Because the environment self-samples on each `reset()`, the `G` members of a GRPO group may not share the same initial state, making the group baseline slightly noisier. For identical states within a group, have `reset()` derive the state deterministically from a shared key."

An external `train_dataset` can supply tasks: "the trainer samples one row, uses its `"prompt"` column as the
prompt, and passes the row's other columns to `reset()` as keyword arguments". [raw]

From the OpenEnv integration page (https://raw.githubusercontent.com/huggingface/trl/v1.14.1/docs/source/openenv.md,
rendered https://huggingface.co/docs/trl/main/en/openenv) [raw]:

> "**Multi-turn loop**: The trainer generates a completion, parses tool calls, executes `echo()`, appends the result, and generates again, until the model stops calling tools or `max_completion_length` is reached."

> "The `max_completion_length` parameter limits the **total number of tokens across the entire multi-turn conversation** (all model generations + tool results combined), not just a single generation."

> "**Error handling**: If a tool method raises an exception (e.g., `ValueError("Game over.")`), the trainer catches it and feeds the error message back to the model as a tool response. This is the recommended way to signal that an action is invalid or that the episode has ended."

> "Tools must be **individual methods** with descriptive names and typed arguments (e.g., `guess(word: str)`, `move(direction: str)`). We do not recommend using generic methods like `step(action)`…"

> "`__init__(self)` _(optional)_: If provided, must take no arguments."

Other requirements [raw]:

- Tools need `transformers>=5.0.0` (source check at `grpo_trainer.py` ~line 601).
- "The GRPO tool call loop requires the chat template to be *prefix-preserving*… For known model families (e.g. Qwen3, DeepSeek-V3), TRL automatically swaps in a patched training template when tools are enabled." A `qwen2_5_training.jinja` patched template ships (https://raw.githubusercontent.com/huggingface/trl/v1.14.1/docs/source/chat_templates.md), and Qwen2.5 is in the "Tested with" list (`Qwen/Qwen2.5-0.5B-Instruct`).
- Tool-result tokens are masked out of the loss (`tool_mask`: "0 for tool result tokens, 1 elsewhere"; source `_tool_call_loop`). Reward arrives once per completed rollout, which matches "reward at the end".
- Logged metrics include `tools/call_frequency` and `tools/failure_frequency`.
- Both features carry the warning: "This feature is experimental and may change or be removed at any time without prior notice."

**How the native loop behaves at the edges (read from source, v1.14.1 `_tool_call_loop` and `chat_template_utils.parse_response`) [raw]:**

1. Tool calls are obtained from `parse_response(...)`, i.e. the model's **native chat-template format**
   (for Qwen: `<tool_call>{"name": …, "arguments": …}</tool_call>`), not a fenced JSON block.
2. Malformed tool calls: `parse_response` docstring — "If parsing fails (e.g., due to malformed tool calls like
   `<tool_call>{"type":"function"</tool_call>`), falls back to decoding as plain text." The result has no
   `tool_calls`, so that sample **leaves the loop**; the model gets no error observation.
3. Unknown tool name, a raised exception, or an unsupported call type → `{"error": str(e)}` is appended as the
   tool message and counted in `tools/failure_frequency`. The episode continues.
4. There is no "done" signal from the environment. The loop continues while the latest turn has tool calls and
   `iteration_num < max_tool_calling_iterations`. A tool result that would push the sample past
   `max_completion_length` or the model context is rolled back and the sample exits.

**PLAN IMPACT (A).** ToolGym's `architecture-contract` §3 says: one tool call per turn as JSON in a fenced
block; "malformed output produces an **error observation returned to the model** — never a crash, never a
lenient best-effort parse"; episode ends on `final_answer` or turn cap. Against the native loop:

| ToolGym contract | Native `environment_factory` behaviour | Fit |
|---|---|---|
| Up to 8 turns | `max_tool_calling_iterations=8` | fits |
| Reward at episode end from the verifier | `get_reward()` or `reward_funcs` reading `environments` | fits |
| Deterministic task per group | `reset(**row)` from a dataset row | fits |
| Tool call = JSON in a fenced block, strict parser | Native `<tool_call>` template format, parsed by transformers | **does not fit** |
| Malformed call → error observation, episode continues | Malformed call → plain text, episode ends silently | **does not fit** |
| `final_answer(answer)` tool ends the episode | No env-driven termination; ends when the model emits a turn with no tool call | **does not fit** as a tool; fits if the final answer is the plain (non-tool) reply |
| Gym `step(action)` | Generic `step(action)` explicitly discouraged; individual typed methods expected | adapter class needed |

### 1.4 The workaround when the native loop does not fit: `rollout_func`

Docstring, verbatim [raw]:

> "rollout_func (`RolloutFunc`, *optional*): Function to use for generating completions. It receives the list of prompts allocated to the current process and the trainer instance. It must return a dict with `"prompt_ids"`, `"completion_ids"`, and `"logprobs"` fields, and can optionally return `"logprob_token_ids"` (same shape as `"logprobs"`). Any other fields are forwarded to the reward functions. The function receives the raw per-process prompt slice with no duplication; it is responsible for returning the correct number of completions per prompt (see `num_generations` / `num_generations_eval` on the trainer). This feature is experimental and may change or be removed at any time without prior notice."

Type: `RolloutFunc = Callable[[list[str], "GRPOTrainer"], dict[str, Any]]`. [raw]

Docs' own guidance [raw]: "**`rollout_func`**: You write the entire generation and environment interaction loop
yourself. This gives full control over how completions are produced, how tools are executed, and how rewards are
computed. Use `rollout_func` when `environment_factory` doesn't fit your use case."

Details from source [raw]:

- When `rollout_func` is set and `use_vllm=True`, the trainer still calls `self.vllm_generation.sync_weights()`
  before invoking it ("Keep vLLM weights in sync for custom rollouts that rely on vLLM utilities").
- An optional `"env_mask"` field is honoured: "Support custom env_mask from rollout_func (e.g., for environment
  feedback masking). Internally treated as tool_mask - marks model tokens (1) vs external tokens (0)".
- So the exact workaround is: `training/rollout.py` runs the ToolGym episode loop itself (own strict parser,
  own error observations, own `final_answer` termination) against vLLM, and returns per episode
  `prompt_ids` (initial prompt), `completion_ids` (every later token: model turns **and** observation turns,
  concatenated), `logprobs` (sampled-token log-probs for model tokens, placeholder for observation tokens),
  `env_mask` (1 for model tokens, 0 for observation tokens), plus any extra fields (e.g. the verifier reward or
  the transcript) which are forwarded to `reward_funcs`. It must return `num_generations` episodes per prompt.

Two options, then, for the owner (not a recommendation to change the plan):

- **Keep the contract, use `rollout_func`.** Preserves the strict-parser design and the planned
  `training/rollout.py`. Cost: an experimental API, and the token-level bookkeeping (ids, log-probs, mask,
  prefix-preserving template) becomes ToolGym's responsibility.
- **Change the contract to native tool calls and use `environment_factory`.** Least code, officially
  "recommended", matches TRL's SQL example. Cost: malformed calls end episodes rather than producing error
  observations (which removes the "malformed-JSON exploitation of parser leniency" gallery case), the final
  answer becomes the plain reply, and the prompted baseline must use the same native format.

### 1.5 vLLM modes and LoRA sync

Verbatim [raw] (`grpo_trainer.md`, `vllm_integration.md` at v1.14.1; rendered https://huggingface.co/docs/trl/main/en/vllm_integration):

> "TRL currently only supports vLLM versions from `0.20.0` to `0.30.0`."

> "**Colocate mode** … vLLM runs inside the trainer process and shares GPU memory with the training model. This avoids launching a separate server and can improve GPU utilization, but may lead to memory contention on the training GPUs. This is the default mode."

> "**Server mode** … vLLM runs as a separate process on dedicated GPUs and communicates with the trainer via HTTP."

> "Make sure that the server is using different GPUs than the trainer, otherwise you may run into NCCL errors."

Server launch required by TRL:

```
VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --max-logprobs -1
```

with the table note: "`--weight-transfer-config '{"backend": "nccl"}'` — Enables the NCCL weight-transfer engine.
Use `"ipc"` instead when the trainer and the server share a GPU." and "`VLLM_SERVER_DEV_MODE=1` … also exposes
vLLM's other development endpoints, so keep the server on a trusted network." `trl vllm-serve` is deprecated.

> "The trainer asks for completions on the OpenAI-compatible `/v1/completions` endpoint, sending the prompt token IDs. … The server only generates. After each optimizer step the trainer streams the updated weights into it over NCCL, announcing them with `/start_weight_update` and `/update_weights` and committing them with `/finish_weight_update`."

**How LoRA reaches vLLM** (source: https://raw.githubusercontent.com/huggingface/trl/v1.14.1/trl/generation/vllm_generation.py) [raw]:
in `_iter_named_params`, for a PEFT model the trainer calls `model.merge_adapter()`, iterates the base parameter
names ("Skip PEFT layers: they don't exist in vLLM, and they are merged already."), then `model.unmerge_adapter()`.
In colocate mode each tensor is loaded with `…model_runner.model.load_weights([(name, param)])`; in server mode
`vllm_client.update_named_params(...)`. Afterwards the vLLM prefix cache is reset. The sync is triggered when
`self.state.global_step != self._last_loaded_step`.

**PLAN IMPACT (B).** vLLM always holds a **full merged copy** of the weights; LoRA adapters are never hot-loaded.
Memory planning must count two full copies of the base model (trainer + vLLM) in colocate mode.

Training–inference mismatch: "By default, Truncated Importance Sampling is activated for vLLM generation to
address the generation-training mismatch that occurs when using different frameworks." (`vllm_importance_sampling_correction=True`,
mode `"sequence_mask"`, clip max 3.0). This is why `logprobs` are a required return of `rollout_func`. [raw]

QLoRA + vLLM is discouraged by TRL's own notebook: "we do not enable vLLM because we are using **QLoRA**, which
updates the quantized vLLM model weights at every step. Enabling vLLM in this setup can cause weight precision
issues and make convergence more challenging." [raw]
https://github.com/huggingface/trl/blob/v1.14.1/examples/grpo_qlora/grpo_qlora.ipynb — consistent with the plan's
LoRA + bf16 (no quantisation).

A non-vLLM alternative exists: `use_transformers_continuous_batching=True` — "a drop-in upgrade with no server
setup or weight synchronization. It runs in-process and is well-suited for single-GPU training or
memory-constrained environments. For maximum generation throughput at scale, use vLLM instead." [raw]

### 1.6 Dependency compatibility at the latest versions [raw]

- `vllm` 0.30.0 (2026-09-22) requires `transformers>=5.10.4` and `torch==2.13.0`; wheels:
  `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, sdist. https://pypi.org/pypi/vllm/json
- `transformers` latest 5.18.0 (2026-09-30); `peft` latest 0.21.2 (2026-10-01).
- So `trl==1.14.1` + `vllm==0.30.0` + `transformers>=5.10.4` satisfies the `>=5.2.0` requirement of
  `environment_factory`. (The AsyncGRPO page still warns that "`vllm` and `transformers` have conflicting
  dependency constraints" and suggests `--no-deps`; I did not test whether that warning is stale.)

---

## 2. Alternatives for multi-turn agentic GRPO on small models

Repo metadata from the GitHub API [raw]; PyPI metadata from the PyPI JSON API [raw].

**`verifiers` (Prime Intellect; "Originally created by Will Brown").** MIT; PyPI `verifiers` 0.3.1 (2026-08-24),
570 releases since 2025-01; repo ~4.7k stars, pushed today. It is an environment/eval library, not a trainer:
"verifiers is tightly integrated with the Environments Hub, as well as our training framework prime-rl and our
Hosted Training platform." Multi-turn and tools are first-class. **But the API was rewritten**: the docs say
"verifiers v1 (`verifiers.v1`), built around tasksets, harnesses, and traces. This is what environments should
target. The legacy v0 stack (`import verifiers as vf`) has been removed." Tools are now "installed as MCP servers
into the harnesses". Most tutorials and blog posts written against `vf.ToolEnv` / `vf.MultiTurnEnv` are therefore
stale. Fit for a 1.5B model on 16–24 GB depends on the trainer (see prime-rl). Honest read: excellent for
publishing an environment to an audience, a moving target as a dependency.
https://github.com/PrimeIntellect-ai/verifiers · https://raw.githubusercontent.com/PrimeIntellect-ai/verifiers/HEAD/docs/overview.md

**Prime Intellect Environments Hub + `prime-rl`.** `prime-rl` is Apache-2.0, ~2.1k stars, "Agentic RL Training at
Scale", "capable of scaling to 1000+ GPUs", fully asynchronous, vLLM for inference. Its own README sizes the
basics as: SFT check "requires 1 GPU", "the full RL stack (inference + orchestrator + trainer) runs end-to-end
(*this requires 2 GPUs*)"; Wordle with `Qwen3-1.7B` "Can be trained on a 2-4 H100 GPUs in a few hours";
alphabet-sort with `Qwen3-4B-Instruct-2507` via LoRA "on a single H100 GPU in just over an hour". Multi-turn and
tool calling are covered. Honest read: the most capable open multi-turn RL stack, but designed around more
hardware than one 24 GB card; a poor match for this budget. The Hub is a distribution channel worth considering
for the finished environment, independent of what trains it.
https://github.com/PrimeIntellect-ai/prime-rl

**OpenPipe ART.** Apache-2.0; PyPI `openpipe-art` 0.5.20 (2026-09-09), `requires_python >=3.12`; ~10.8k stars.
"Train multi-step agents for real-world tasks using GRPO." Client/server split: the client is OpenAI-compatible;
"Completion requests are routed to the ART server, which runs the model's latest LoRA in vLLM"; "The server
trains your model using GRPO… saves the newly trained LoRA to a local directory and loads it into vLLM."
Multi-turn is the core use case (examples include "Qwen 2.5 3B masters the NWS MCP server", Tic Tac Toe and
Codenames on Qwen 2.5 3B). `LocalBackend` "runs a vLLM server and either an Unsloth or torchtune instance on
whatever machine your agent itself is executing" [summ]; no VRAM figure is published [summ]. The project now
leads with W&B Serverless RL. Honest read: the closest architectural match to "my rollout code talks to an
OpenAI endpoint and LoRA is hot-loaded", and probably the least friction for multi-turn. Costs: it hides the
trainer (weakening the "I understand GRPO" story), ships RULER LLM-judge rewards as the easy path (the opposite
of this project's verifier thesis), and its centre of gravity is a hosted service.
https://github.com/OpenPipe/ART · https://art.openpipe.ai/getting-started/installation-setup

**Unsloth GRPO notebooks.** Apache-2.0 (library); notebooks repo LGPL-3.0; PyPI `unsloth` 2026.9.14; ~77k stars.
Wraps TRL's `GRPOTrainer` with memory optimisations and `fast_inference=True` vLLM that shares weights with the
trainer ("share[s] vLLM's weight space directly which removes the double memory usage of the model weights")
[summ]. VRAM rule of thumb for QLoRA 4-bit: "the model parameters = the amount of VRAM you will need"; LoRA
16-bit about 4× more; "Wait for at least 300 steps for the reward to actually increase"; apply GRPO to models
"at least 1.5B in parameters" [summ]. The RL guide does not document multi-turn/tool-calling RL [summ]; the
OpenEnv README links one Unsloth notebook (2048 on gpt-oss-20B). "Works on Linux, Windows, Colab, Kaggle; NVIDIA
GPUs" [raw, TRL's Unsloth page]. Honest read: the best published route to low VRAM for single-turn GRPO, and
useful as a memory fallback under TRL; not a multi-turn framework.
https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide · https://raw.githubusercontent.com/huggingface/trl/v1.14.1/docs/source/unsloth_integration.md

**Hugging Face OpenEnv.** BSD-3-Clause; PyPI `openenv` 0.7.0 (2026-10-01; first release 0.3.0 on 2026-06-02;
the older `openenv-core` stopped at 0.3.0); ~2.6k stars; repo now `huggingface/OpenEnv` (redirected from
`meta-pytorch/OpenEnv`). "An e2e framework for creating, deploying and using isolated execution environments for
agentic RL training, built using Gymnasium style simple APIs", served over WebSocket/containers. README warning:
"OpenEnv is currently in an experimental stage. You should expect bugs, incomplete features, and APIs that may
change in future versions." It is an environment standard, not a trainer; TRL, Unsloth, ART, Oumi and others
consume it. Its bundled env list has no SQL environment (I listed `envs/`: coding, git, finqa, textarena,
browsergym, … no text-to-SQL). Honest read: wrapping ToolGym as an OpenEnv environment later would be a cheap
distribution win, but OpenEnv adds a server hop and a young API that the core does not need.
https://github.com/huggingface/OpenEnv

**Others (metadata only, not evaluated in depth).** `NousResearch/atropos` (MIT, ~1.4k stars, environments
framework, last push 2026-07-04); `rllm-org/rllm` (Apache-2.0, ~5.9k stars); `meta-pytorch/torchforge`
(BSD-3-Clause, ~0.7k stars, "PyTorch-native post-training at scale"); `thinking-machines-lab/tinker-cookbook`
(Apache-2.0, ~4.2k stars, hosted fine-tuning API). TRL itself also ships `experimental.async_grpo.AsyncGRPOTrainer`
(server-mode vLLM, `vllm>=0.22.0`, `transformers>=5.2.0`, rollout worker in a separate CPU-only process, everything
passed to it must be picklable).

**Is TRL still a sound choice?** On the evidence: yes for this scope. It is the only option above that is (a) a
plain, inspectable trainer the from-scratch appendix can be validated against, (b) documented for single-GPU
colocated vLLM with small Qwen models, and (c) now multi-turn-capable. The pain points are concrete rather than
structural: the protocol mismatch in §1.3, the experimental status of the two multi-turn entry points, the fast
release cadence, and the two-copies-of-weights memory cost. None of the alternatives removes all of these; ART
removes the protocol mismatch at the cost of hiding the algorithm.

---

## 3. Memory feasibility

### 3.1 Published data points

| Source | Model / method | Config | Hardware, memory, time | Label |
|---|---|---|---|---|
| TRL `grpo_qlora.ipynb` | `Qwen/Qwen2-7B-Instruct`, **QLoRA 4-bit**, r=32, single-turn, no vLLM | `num_generations=8`, `per_device_train_batch_size=8`, `max_completion_length=256`, `max_steps=500`, Liger, `paged_adamw_8bit` | Tesla T4, "Max memory = 14.741 GB"; "Peak reserved memory = 8.832 GB"; "47228.679 seconds used for training" (≈13.1 h) | [raw] cell outputs |
| same notebook, model menu comments | `Llama-3.2-3B-Instruct` "~5.7GB VRAM"; `LFM2.5-1.2B-Instruct` "~1.12 GB VRAM"; `Qwen3-8B` "~9.9GB" | same config | T4 | [raw] |
| TRL `grpo_wordle.ipynb` (multi-turn, OpenEnv) | `Qwen/Qwen3-1.7B`, **full fine-tune** (no `peft_config`), colocated vLLM | `num_generations=2`, batch 1, `gradient_accumulation_steps=64`, `max_completion_length=1024`, `vllm_gpu_memory_utilization=0.15`, `vllm_max_model_length=3072`, gradient checkpointing | Colab-badged; docs call colocate "1 GPU, recommended". No memory or time output is committed in the notebook. | [raw] |
| TRL `grpo_sql_agent` (multi-turn tools) | `Qwen/Qwen3-1.7B`, colocated vLLM | `max_completion_length=1024`, `max_steps=400`, defaults otherwise | Hardware not stated | [raw] |
| `Chaoqi31/text2sql-agent-rl` | `Qwen3.5-9B`, LoRA r16, TRL GRPO, colocated vLLM, agentic SQL | "150 steps, group size 4, lr 1e-5, KL 0 — fits a single 96 GB GPU" | 96 GB card | [raw] README |
| `prime-rl` examples | `Qwen3-1.7B` Wordle (full FT); `Qwen3-4B` LoRA | — | "2-4 H100 GPUs in a few hours"; "single H100 GPU in just over an hour" | [raw] README |
| Unsloth RL guide | rule of thumb | QLoRA 4-bit ≈ params in GB; LoRA 16-bit ≈ 4× | "you may need to trade for a minimum of 12 hours" | [summ] |
| Arctic-Text2SQL-R1 | 7B/14B/32B, single-turn | 16 rollouts/sample, batch 256 | 8 nodes × H100-80GB | [summ] arXiv 2505.20315 |
| SQL-R1 | Qwen2.5-Coder 3B/7B/14B, single-turn | rollout 8, max response 2048, lr 3e-7 | "8 GPUs, each possessing 80 GB" | [summ] arXiv 2504.08600 |

URLs: https://github.com/huggingface/trl/tree/v1.14.1/examples ·
https://github.com/Chaoqi31/text2sql-agent-rl · https://github.com/PrimeIntellect-ai/prime-rl ·
https://arxiv.org/abs/2505.20315 · https://arxiv.org/abs/2504.08600

I found **no** published measurement of GRPO + LoRA (bf16, unquantised) on a ~1.5B model with multi-turn
episodes and colocated vLLM. The numbers below are estimates.

### 3.2 Estimate for Qwen2.5-1.5B-Instruct [est]

Facts used [raw]: `model.safetensors` is 3.09 GB (bf16); `vocab_size` 151,936; 28 layers; hidden 1536
(https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

- Trainer copy of the weights: ~3.1 GB. LoRA parameters and optimizer state: tens of MB.
- vLLM colocated copy: ~3.1 GB of weights **plus** KV cache, all inside `vllm_gpu_memory_utilization × total VRAM`.
- The dominant training activation is the logits tensor: sequence × 151,936 × 2 bytes ≈ **0.62 GB per
  2,048-token sequence in bf16**, more once cast to fp32 for the log-softmax. A training micro-batch of 8
  sequences at 2–4k tokens is therefore several GB to >10 GB from logits alone. Multi-turn episodes are long
  (prompt + up to 8 turns + row-capped results), so `per_device_train_batch_size` must stay small (1–2) with
  gradient accumulation — the same shape TRL's Wordle notebook uses (batch 1, accumulation 64).
- Gradient checkpointing is on by default in TRL ("enabled by default in all trainers").

**24 GB card, vLLM colocated: should fit.** With `vllm_gpu_memory_utilization≈0.3` (7.2 GB: 3.1 GB weights +
~4 GB KV) and ~3.1 GB for the trainer's weights, roughly 13 GB remains for activations — comfortable at batch
1–2 and episode budgets of 2–4k tokens. Levers if it does not: `vllm_enable_sleep_mode=True` (offloads vLLM
weights and cache during the optimiser step, at a latency cost), lower `max_completion_length`, smaller G, or
`use_transformers_continuous_batching=True` (no second weight copy). TRL also provides a sizing helper:
https://huggingface.co/spaces/trl-lib/recommend-vllm-memory (not exercised here).

**16 GB T4: plausible only with compromises, and not recommended as the baseline.** ~14.7 GB is usable. Two
bf16 weight copies take ~6.2 GB before any KV cache or activations; sleep mode or continuous batching (single
copy) would be needed, with batch 1 and a ~2k-token episode budget. Separately, the T4 is slow for this
workload (the 7B QLoRA notebook took ~13 h for 500 steps at 256 completion tokens) and its bf16/vLLM support
is listed under "Unverified". The plan's 24 GB envelope is the right call.

**Wall-clock per step:** no published figure for this configuration. Expect the rollout phase to dominate
(G episodes × up to 8 sequential generation turns each, per task). To be measured in Phase 4 and recorded;
do not quote a number before then.

---

## 4. Licenses

### 4.1 Models

| Model | Licence | Evidence |
|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | **Apache-2.0** | HF API `cardData.license = "apache-2.0"`, `license_link` → repo `LICENSE`; LICENSE file opens "Apache License / Version 2.0, January 2004" [raw / summ]. Revision sha `989aa7980e4c…`, last modified 2024-09-25. https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct |
| `Qwen/Qwen2.5-3B-Instruct` | **Qwen Research License (non-commercial)** | HF API `license = "other"`, `license_name = "qwen-research"`; LICENSE file title "Qwen RESEARCH LICENSE AGREEMENT", release date September 19, 2024 [raw]. sha `aa8e72537993…`. https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE |

Your belief about the 3B is correct. Key clauses, verbatim [raw]:

> "1.i. "Non-Commercial" shall mean for research or evaluation purposes only."
> "2.a. You are granted a non-exclusive, worldwide, non-transferable and royalty-free limited license … to use, reproduce, distribute, copy, create derivative works of, and make modifications to the Materials FOR NON-COMMERCIAL PURPOSES ONLY."
> "2.b. If you are commercially using the Materials, you shall request a license from us."
> "3.a. You shall give any other recipients of the Materials or derivative works a copy of this Agreement;"
> "3.c. You shall retain … the following attribution notices within a "Notice" text file …: "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved.""
> "4.b. If you use the Materials or any outputs or results therefrom to create, train, fine-tune, or improve an AI model that is distributed or made available, you shall prominently display "Built with Qwen" or "Improved using Qwen" in the related product documentation."

Consequences for the 3B stretch: training and reporting results for a research portfolio is within "research or
evaluation purposes". Publishing a 3B LoRA adapter means shipping the agreement, the Notice file, and the
"Built with Qwen" line, and the adapter is not commercially usable by others. Clause 4.b also reaches models
trained on the 3B's **outputs**. For reference, same check on neighbours [raw]: Qwen2.5-0.5B, -7B, Qwen3-1.7B
and Qwen2.5-Coder-1.5B are `apache-2.0`; Qwen2.5-Coder-3B is `qwen-research`.

### 4.2 Spider

- Project page: "Download a copy of the dataset (distributed under the CC BY-SA 4.0 license)". [raw]
  https://yale-lily.github.io/spider
- HF mirror `xlangai/spider`: `license: cc-by-sa-4.0`. [raw] https://huggingface.co/datasets/xlangai/spider
- The code repo `taoyds/spider` is Apache-2.0 — that covers the evaluation scripts, not the data. [raw]

### 4.3 BIRD

- Project page, news item dated Apr. 27, 2024: "Due to large volume of requests, we now modify the license of
  our data to CC BY-SA 4.0. However, we will not take responsibility of any bad purposes by using our data.
  Since we develop this benchmark for research and healthy application only." [raw] https://bird-bench.github.io/
- The original paper's datasheet said otherwise: "we claim that this dataset should be distributed under
  CC BY-NC 4.0." [raw, ar5iv rendering of arXiv 2305.03111] — superseded by the 2024 site statement, but it is
  why older write-ups call BIRD non-commercial.
- HF datasets `birdsql/bird_mini_dev`, `birdsql/bird23-train-filtered`, `birdsql/bird_sql_dev_20251106`:
  `cc-by-sa-4.0`. `bird-bench/mini_dev` README carries a CC BY-SA 4.0 badge. [raw]
- **Databases**: the paper's appendix B.10, "Distribution of Open-source Databases": "The databases in Bird are
  all in accordance with one of following licenses:" Public Domain, CC-BY 4.0, CC-BY-SA 4.0, GPL, CPOL, CC0.
  [raw, ar5iv] https://ar5iv.labs.arxiv.org/html/2305.03111. I found no per-database licence mapping, and the
  site statement does not separate questions from databases.

### 4.4 Can adapted Spider/BIRD questions go into an Apache/MIT PyPI package?

Not legal advice; this is a reading of the licence texts.

CC BY-SA 4.0 [summ, https://creativecommons.org/licenses/by-sa/4.0/legalcode.en]:

- Adapted Material includes material "translated, altered, arranged, transformed, or otherwise modified".
- §3(b)(1): "The Adapter's License You apply must be a Creative Commons license with the same License Elements,
  this version or later, or a BY-SA Compatible License."
- §3(a)(1): retain creator identification, copyright notice, licence notice, disclaimer notice, and a URI to the
  material; indicate if you modified it.
- Compatible licences for BY-SA 4.0 are only Free Art License 1.3 and GPLv3 (one-way). Apache-2.0 and MIT are
  not listed. [summ] https://creativecommons.org/share-your-work/licensing-considerations/compatible-licenses/

Verdict:

1. **Permissible** to include adapted Spider/BIRD questions and gold SQL — both licences allow adaptation and
   redistribution, including commercially.
2. **Not permissible to relicense those items as Apache/MIT.** The adapted task files must be offered under
   CC BY-SA 4.0 (or later / GPLv3). A Japanese translation of a Spider/BIRD question is an adaptation.
3. The **code** can stay Apache/MIT. The clean structure is a mixed-licence distribution: code under
   Apache/MIT; adapted task files in a clearly separated directory with their own `LICENSE` (CC BY-SA 4.0), a
   `NOTICE`/attribution file naming Spider (Yu et al., EMNLP 2018, https://arxiv.org/abs/1809.08887) and BIRD
   (Li et al., https://arxiv.org/abs/2305.03111) with links, a statement that items were modified, and per-task
   provenance (source dataset + original id). PyPI metadata should declare both licences
   (`Apache-2.0 AND CC-BY-SA-4.0`).
4. Obligations follow the data, not the package: anyone who redistributes or further adapts those task files
   must keep attribution and share alike. Hand-written and LLM-synthesised tasks carry no such obligation.
5. Simplest alternative that keeps a single licence: ship only original (hand-written + synthesised-and-verified)
   tasks in the wheel, and keep Spider/BIRD-derived items as an optional, separately licensed download.
6. Since ToolGym uses its **own** schemas and seeded generators, BIRD's heterogeneous database licences
   (including GPL and CPOL) are not triggered — provided no BIRD/Spider database content is copied. Whether a
   question re-targeted to a new schema is still "Adapted Material" is a judgment call; treating it as adapted
   is the conservative choice.

---

## 5. Name availability

- **PyPI**: `https://pypi.org/pypi/toolgym/json` → **404**; also 404 for `tool-gym`, `tool_gym`. The name is
  unregistered today. [raw] (The HTML page https://pypi.org/project/toolgym/ returned a client-challenge page to
  the fetch tool; the JSON API is the authoritative check.)
- **Existing uses of the name** [raw]:
  - arXiv **2601.06328 v1** (2026-01-09): "ToolGym: an Open-world Tool-using Environment for Scalable Agent
    Testing and Data Curation" (5,571 tools across 204 apps; submitted to ACL 2026). **v2 (2026-04-19) renamed
    the paper "C-World: A Computer Use Agent Environment Creator"**; the code repo `Ziqiao-git/ToolGym` now
    redirects to `Ziqiao-git/C-World`. https://arxiv.org/abs/2601.06328v1 · https://arxiv.org/abs/2601.06328
  - Hugging Face org **`ToolGym`** is still live: Space `ToolGym/leaderboard`; datasets
    `ToolGym/long-horizon-traj`, `-eval`, `short-horizon-traj`, `-eval`; models
    `ToolGym/qwen2.5-7b-instruct-toolgym`, `ToolGym/qwen3-8b-toolgym`. https://huggingface.co/ToolGym
  - GitHub `BenjisCollector/toolgym` (MIT, 0 stars, created 2026-06-22): "Gymnasium RL environment for LLM tool
    use (agentic RL)" — the same pitch in miniature. `BrandonDucar/toolgym` (Apache-2.0, 1 star).
- **Verdict**: installable name is available; the brand is not clean. A reader searching "ToolGym" finds the
  arXiv v1 title and the HF org first. The original authors moving to "C-World" lowers the risk but the HF
  artefacts and search results persist. Registering the PyPI name early would at least prevent squatting.
- **Fallbacks** (all `404` on the PyPI JSON API today; GitHub name search in parentheses) [raw]:
  1. **`turnsql`** (0 repos) — says multi-turn + SQL; cleanest.
  2. **`querydojo`** (1 repo, 1 star).
  3. **`sqldojo`** (6 small repos, 0 stars each).
  Also free: `toolgym-sql`, `stepsql`, `rowgym`. Already taken: `sqlgym` (see §6), `querygym`, `sqlproof`.

---

## 6. Prior art

### 6.1 What exists

| Work | What it does | Relation to ToolGym |
|---|---|---|
| **TRL `examples/grpo_sql_agent`** (Apache-2.0; https://github.com/huggingface/trl/tree/v1.14.1/examples/grpo_sql_agent) [raw] | `Qwen/Qwen3-1.7B`, native `tools=[query_biogrid]`, colocated vLLM, one single-table SQLite DB (BioGRID), **yes/no** questions. Three hand-shaped rewards: correctness (`*yes*`/`*no*`), structure, and a query reward that hard-codes "−1.0 if `limit 1` in q", "−0.5 if no ` where `", "−1.5 for more than 3 queries", "+2.0 if results support the answer". | The official example already bakes in anti-degenerate heuristics by hand and uses a binary answer a coin flip gets right half the time. It is a ready-made contrast for "why programmatic result-set verification". |
| **`Chaoqi31/text2sql-agent-rl`** (no licence; 2 stars; created 2026-06-21; https://github.com/Chaoqi31/text2sql-agent-rl) [raw] | TRL GRPO + LoRA r16 + colocated vLLM; `Qwen3.5-9B` agent with `list_tables` / `describe_table` / `run_sql` over read-only SQLite; BIRD. Reports +4.7 pt (execution-only reward) and +7.2 pt (partial-credit reward) EX on BIRD-dev; "Single training seed"; 96 GB GPU. Includes an "intentionally gameable foil" reward arm (`0.2·describe + 0.3·executable + exec`). | The closest thing to this project. Same trainer, same architecture, same tool shape. Differs in scale (9B, 96 GB), benchmark (BIRD, gold-SQL-similarity partial credit), seeds (one), and no reusable env package. |
| **Arctic-Text2SQL-R1** (arXiv 2505.20315) [summ] | GRPO, single-turn, 7B/14B/32B, SFT warm-start, 64 H100. Reward: 1.0 exec match, 0.1 executable, 0 otherwise. Argues elaborate rewards "risk encouraging reward hacking and brittle behaviors". | The strongest published argument for outcome-only reward — relevant to the shaping ablation. |
| **SQL-R1** (arXiv 2504.08600) [summ] | SFT + GRPO on Qwen2.5-Coder 3B/7B/14B, single-turn. Layered format/execution/result/length rewards. Ablation notes that down-weighting execution/result rewards degrades performance "due to potential reward hacking". | Shaped-reward counterpoint; smallest model is 3B. |
| **Reasoning-SQL** (arXiv 2503.23157) [raw abstract] | GRPO with partial rewards: schema-linking, AI feedback, n-gram similarity, syntax check. | Shaped rewards that depend on gold SQL text. |
| **Reward-SQL** (arXiv 2505.04671) [summ] | Process-supervised rewards; warns that an improper combination gives "reward hacking … where the model over-optimizes high process scores instead of producing the correct final answers." | Direct statement of the shaping-farming failure mode. |
| **Think2SQL** (arXiv 2504.15077), **CogniSQL-R1-Zero** (2507.06013), **"Reinforcing Code Generation…"** (2506.06093) [raw abstracts] | RLVR/GRPO for text-to-SQL; partial-credit vs sparse execution rewards; 7B–14B. The last reports 31.49 → 49.83 accuracy from QA-pair-only supervision. | Single-turn. |
| **SLM-SQL** (arXiv 2507.22478; `CycloneBoy/slm_sql`, Apache-2.0) [raw README] | SFT + RL post-training of 0.5B–1.5B models; 1.5B reaches 67.08% EX on BIRD dev with self-consistency. | Shows 1.5B-class models can learn text-to-SQL — but with large-scale SFT on SynSQL-2.5M first. |
| **InterCode** (arXiv 2306.14898; `princeton-nlp/intercode`, MIT) [raw] | Interactive coding as "a standard reinforcement learning (RL) environment, with code as actions and execution feedback as observations"; Bash/SQL/Python; Docker; SQL env built on Spider. | The original gym-style interactive SQL environment (2023). Benchmark-oriented, last pushed 2024-05. |
| **`sqlgym`** (PyPI 0.1.2, 2024-04; `KYLN24/sqlgym`, Apache-2.0, 3 stars) [raw] | "A portable Gymnasium environment of SQLite database." | Name-adjacent; dormant since 2024. |
| **BIRD-Interact** (arXiv 2510.05318), **Spider 2.0** (2411.07763) [raw abstracts] | Multi-turn / agentic evaluation benchmarks with user simulators and enterprise workflows. | Evaluation, not small-model training. |

Several other small "GRPO text-to-SQL fine-tuning" repos exist on GitHub (e.g. `yai333/Text-to-SQL-GRPO-Fine-tuning-Pipeline`,
54 stars). I did not confirm whether the Prime Intellect Environments Hub hosts a text-to-SQL environment
(listing requires the dashboard); the `verifiers` repo's bundled `environments/` directory has none.

### 6.2 What the literature says about reward hacking in text-to-SQL RL

- Papers assert the risk and choose rewards to avoid it (Arctic), or report it in one sentence of an ablation
  (SQL-R1, Reward-SQL). **None of the sources above publishes actual hacked transcripts with diagnosis and fix.**
- TRL's own example encodes the anticipated hacks as hand-written penalties (`LIMIT 1`, missing `WHERE`, too
  many queries) without evidence that they occurred.
- `text2sql-agent-rl` includes a deliberately gameable reward arm, but the README shows no gallery of episodes.
- Execution-match false positives (a wrong query whose result happens to equal gold) are a known limitation of
  EX as a metric; I did not find a text-to-SQL RL paper that measures a verifier's false-reward rate by audit.

### 6.3 What would make ToolGym distinct rather than a repeat

1. **A documented hacking gallery** — real transcripts → why reward leaked → fix → retrain delta. This is the
   gap; nobody above has published one.
2. **Verifier engineering as a first-class result**: property-based tests plus a hand-audited false-reward rate.
3. **Rigor the nearest neighbour lacks**: 3 seeds with variance (it reports one), a tuned few-shot +
   self-correction baseline (it compares to the untuned base), a fully held-out schema.
4. **Reward that needs no gold SQL text**: result-set verification only; the partial-credit rewards in
   Reasoning-SQL and `text2sql-agent-rl` use n-gram/schema overlap with gold SQL.
5. **Scale and budget**: 1.5B on a 24 GB card, not 9B on 96 GB or 7B+ on 64 H100s; and an honest answer to
   whether RL helps at that scale **without** an SFT warm-start (every strong published result uses one —
   worth naming as a limitation or a possible explanation for a negative result).
6. **Schema names only at reset**, making inspection necessary, with seeded synthetic data rather than
   benchmark databases the base model may have seen.
7. **JA/EN split** — no source above reports Japanese.
8. **A pip-installable environment with zero heavyweight deps**; InterCode needs Docker, OpenEnv needs a server,
   the neighbour is a training repo.

---

## 7. Mac-side development

### 7.1 Does vLLM run on Apple Silicon?

- Upstream vLLM: "vLLM has experimental support for macOS with Apple Silicon. For now, users must build from
  source to natively run on macOS." Requirements: macOS Sonoma or later, Xcode 15.4+, Apple Clang ≥ 15.0.0.
  "Currently the CPU implementation for macOS supports FP32 and FP16 datatypes." "Currently, there are no
  pre-built Apple silicon CPU wheels." CPU only. [summ] https://docs.vllm.ai/en/latest/getting_started/installation/cpu/
- PyPI confirms: `vllm` 0.30.0 ships `manylinux_2_28_x86_64` and `manylinux_2_28_aarch64` wheels plus sdist — no
  macOS wheel. [raw] https://pypi.org/pypi/vllm/json
- **`vllm-metal`** (`vllm-project/vllm-metal`, Apache-2.0, ~1.8k stars, "Community maintained hardware plugin
  for vLLM on Apple Silicon"): uses MLX as the compute backend under vLLM's API server and scheduler; requires
  "macOS 15 (Sequoia) or later, on Apple Silicon"; installs via Homebrew or a curl script; lists Qwen2.5 as
  supported (example `mlx-community/Qwen2.5-7B-Instruct-4bit`). [raw] https://github.com/vllm-project/vllm-metal
  This machine runs macOS 15.7.7, so the OS requirement is met; behaviour on 8 GB is untested.
- A separate third-party server, `vllm-mlx` (`waybarrios/vllm-mlx`, Apache-2.0), is unrelated to the vLLM project
  despite the name.

**PLAN IMPACT (E).** Because `vllm` (and its `torch==2.13.0` pin) has no macOS wheel, the `[train]` extra should
guard it with a platform marker (e.g. `vllm>=0.20,<=0.30; sys_platform == "linux"`), or `pip install -e ".[train,dev]"`
on the Mac — as `build-and-env` currently describes — will try to build vLLM from source and fail.

### 7.2 Lightweight OpenAI-compatible servers for Qwen2.5-1.5B-Instruct on an 8 GB M2

Model files available [raw, HF API]: `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (official; Q4_K_M 1.12 GB, Q8_0 1.89 GB,
fp16 3.56 GB; Apache-2.0); `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (0.87 GB) and `-8bit`. All fit in 8 GB
unified memory with room to spare at 4–8 bit.

| Server | OpenAI endpoints | Logprobs | Concurrency | Notes |
|---|---|---|---|---|
| **llama.cpp `llama-server`** | `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/responses` | yes (`top_logprobs`) | "Parallel decoding with multi-user support", "Continuous batching", `-np` slots | Official Qwen GGUF; Jinja chat templates on by default; function calling; LoRA adapters loadable (`--lora`). [raw] https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md |
| **`mlx_lm.server`** (mlx-lm 0.32.0, MIT) | `/v1/chat/completions`, `/v1/models` | yes | — | "The MLX LM server is not recommended for production as it only implements basic security checks." Fine for local dev; `adapters` request field. [raw] https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md |
| **Ollama** | `/v1/chat/completions`, `/v1/completions` | **no** (checkbox unticked for both endpoints) | — | `qwen2.5:1.5b` exists in the library; tools and `seed` supported. [raw] https://github.com/ollama/ollama/blob/main/docs/api/openai-compatibility.mdx |

**Recommendation for the Mac:** `llama-server` with the official Q8_0 (or Q4_K_M) GGUF as the default — it has
parallel slots and continuous batching for G-way group sampling, logprobs, and both completion endpoints.
`mlx_lm.server` is the simplest alternative and likely the fastest single-stream option on an M2. Ollama is
fine for chat-level smoke tests but lacks logprobs. `vllm-metal` is the option that most resembles the GPU box
(same `vllm serve` surface); worth a try, not worth depending on.

### 7.3 Is "rollout code talks to an OpenAI-compatible endpoint" viable?

**Yes, for everything that does not compute a gradient**: environment development, parser and episode-loop
tests, the prompted baseline, and evaluation can all use one OpenAI client against llama.cpp on the Mac and
vLLM on the GPU box.

Caveats to design around:

1. **Training rollouts need more than chat text.** TRL needs `prompt_ids`, `completion_ids` and sampled-token
   `logprobs` (§1.4), and its own vLLM client uses `/v1/completions` with prompt **token IDs**, with the server
   started under `--logprobs-mode processed_logprobs --max-logprobs -1`. A `rollout_func` built on an OpenAI
   client must use the completions endpoint with self-applied chat templating and request token-level outputs;
   a chat-completions-only client is not sufficient for training. Keep the transport abstraction narrow:
   "generate text for baseline/eval" and "generate tokens + logprobs for training" are two interfaces.
2. **Weight sync is not an OpenAI feature.** It uses vLLM dev endpoints (`/start_weight_update`,
   `/update_weights`, `/finish_weight_update`) behind `VLLM_SERVER_DEV_MODE=1`; TRL handles it.
3. **Mac results are not GPU results.** GGUF/MLX builds are quantised, and each server applies its own copy of
   the chat template. Use the Mac for correctness of the loop, never for a reported baseline number; baseline
   and RL numbers should come from the same vLLM build on the GPU box.
4. If the native TRL tool loop is adopted instead (§1.3), tool-call formatting comes from the chat template and
   differs between servers' template handling — another reason to pin one format in ToolGym's own prompt/parser
   if the strict-JSON contract is kept.

---

## Unverified / could not confirm

- **Unsloth "5 GB VRAM for Qwen2.5 (1.5B)"** and its 80 GB TRL-vs-Unsloth memory table: seen only in search-engine
  snippets; `https://unsloth.ai/blog/grpo` returned HTTP 403 to direct fetches. Not confirmed from the page.
- **Any measured VRAM / seconds-per-step for GRPO + LoRA (bf16) on a ~1.5B model with multi-turn episodes and
  colocated vLLM.** None found. §3.2 is an estimate.
- **T4 specifics**: whether bf16 autocast is natively supported on a T4 and whether vLLM 0.30.0 supports the
  T4's compute capability — not checked against a live source.
- **Hardware behind TRL's Wordle and SQL-agent examples**: the notebooks commit no memory/time outputs.
- **Whether `trl==1.14.1` + `vllm==0.30.0` + latest `transformers` install cleanly together** (the AsyncGRPO page
  still warns about conflicting constraints). Metadata suggests compatibility; no install was performed.
- **Numerical drift from repeated `merge_adapter()`/`unmerge_adapter()` in bf16** over many steps: plausible
  concern, no source found either way.
- **Single-GPU server mode with the `"ipc"` weight-transfer backend**: documented in one table cell; no worked
  example found, and the GRPO page still says to use different GPUs for server mode.
- **Behaviour of `rollout_func` with `env_mask` in practice**: read from source only; no official example of a
  hand-written multi-turn `rollout_func` was located at v1.14.1 (the code-search API needed authentication).
- **The exact Qwen2.5 native tool-call rendering** under TRL's `qwen2_5_training.jinja`: template existence is
  confirmed; I did not read the template body.
- **ART `LocalBackend` VRAM needs and whether it runs a 1.5B model on 16–24 GB**: the docs give no figure.
- **Text-to-SQL environments on the Prime Intellect Environments Hub**: could not list the hub without the
  dashboard.
- **Per-database licences inside BIRD**, and whether the 2024 CC BY-SA 4.0 change formally covers databases that
  originally carried GPL/CPOL terms.
- **Whether a Spider/BIRD question rewritten for a different schema is legally "Adapted Material"**: a legal
  judgment; treated conservatively as adapted in §4.4.
- **Quotes marked [summ]** (Arctic-Text2SQL-R1, SQL-R1, Reward-SQL bodies; Unsloth docs; vLLM CPU install page;
  ART docs; Creative Commons pages; the 1.5B Apache LICENSE opening lines): substance retrieved, wording not
  verified character-for-character.
- **`vllm-metal` on an 8 GB M2 with Qwen2.5-1.5B**: OS requirement met; not run.
- **PyPI name-similarity rules**: `toolgym` returns 404 today, but PyPI can still reject names it deems too
  similar to existing projects at registration time; only an actual registration confirms availability.
