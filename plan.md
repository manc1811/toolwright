# Toolwright — An Agentic-RL Environment + GRPO Training with Verifiable Rewards

## One-line pitch
A Gym-style multi-turn tool-use environment (natural language → SQL/MCP tool calls → programmatically verified results) where a small model (1–3B) is trained with GRPO/RLVR, benchmarked against a prompted baseline — including a documented "reward hacking gallery" of failures and fixes.

## Why this project (hiring-manager framing)
Your RLHF experience is preference-based (PPO/DPO/ORPO via Axolotl/LLaMA-Factory) — training against static preference data. The frontier skill in 2025+ post-training is *environment-based* RL with verifiable rewards (the DeepSeek-R1 / agentic-RL direction): multi-turn credit assignment, reward design, reward hacking defense. This project is the natural next step from your background rather than a repeat of it, and it converts "ran TRL trainers" into "designs RL training end-to-end." The reward-hacking analysis doubles as the eval-judgment evidence your resume lacks (what did you do when the metric lied?).

**Gaps this closes:** independent research judgment, RL beyond preference tuning, public technical writing, OSS artifact (the environment is reusable by others).

## Target scope
- Small policy model: Qwen2.5-1.5B/3B-Instruct (fits GRPO on a 24GB GPU with LoRA).
- One environment domain done deeply: **text-to-SQL over SQLite** (verifiable: execute both predicted and gold query, compare result sets). Stretch: a second domain with MCP tool calls (file ops in a sandboxed dir with checkable end-state).
- Out of scope: web browsing agents, massive task suites, >7B models, multi-node training.

## Architecture
```
Toolwright environment (pip-installable, Gym-like API)
  ├── Task suite: ~300–500 text-to-SQL tasks over 5–10 SQLite schemas
  │     (seed from Spider/BIRD subsets + synthetic generation, incl. JA-language questions — your niche)
  ├── Episode loop: system prompt + schema → model emits tool calls (execute_sql, inspect_schema)
  │     → env returns real execution results → up to N turns → final answer
  ├── Reward function (the core IP):
  │     outcome: result-set match vs gold query execution (order-insensitive, type-normalized)
  │     process shaping (ablated!): valid-SQL bonus, schema-inspection credit, turn penalty
  │     anti-hacking: gold results NEVER visible to policy; penalize degenerate SELECT-everything
  └── Verifier hardening: result-set comparison edge cases (NULLs, floats, duplicates, empty sets)

Training stack: TRL GRPOTrainer (+ LoRA, bf16) → later reimplement group-relative advantage
  by hand for a "GRPO from scratch" appendix. vLLM for fast rollout generation (your day-job skill, reused well).
Eval: held-out task split, prompted baseline (same model, best-effort prompt + few-shot) vs RL-trained.
```

## The hard parts (what shows critical thinking)
1. **Reward hacking WILL happen** — models learn `SELECT * FROM t LIMIT 1` patterns that accidentally match, or spam schema inspection for shaping credit. Catalog every episode: symptom → diagnosis → reward fix → retrain. This gallery is the most senior artifact in the whole project.
2. **Multi-turn credit assignment** — outcome reward arrives at episode end; do intermediate turns need shaping? Run the ablation (pure outcome vs shaped) and report which actually helps at this scale.
3. **Verifier correctness** — a buggy verifier silently corrupts training. Property-based tests (Hypothesis) on the result-comparison logic; measure false-positive reward rate by hand-auditing 100 episodes.
4. **Honest baseline** — the prompted baseline must be *strong* (good prompt, few-shot, self-correction retries). Beating a strawman proves nothing and panels know it.

## Milestones (8 weeks)
| Week | Deliverable |
|---|---|
| 1 | Environment core: episode loop, SQLite executor sandbox, 50 seed tasks, Gym-like API with tests |
| 2 | Verifier + hardening: result-set comparison, property-based tests, task suite to ~300 (EN + JA questions) |
| 3 | Strong prompted baseline: few-shot + self-correction; establish honest baseline numbers on held-out split |
| 4 | GRPO training loop running end-to-end (TRL + LoRA + vLLM rollouts); first training curves, even if flat |
| 5 | Reward iteration round 1: fix hacking, ablate shaping terms; get a real improvement over baseline |
| 6 | Scale task diversity, retrain best recipe with 3 seeds; JA vs EN performance breakdown |
| 7 | (Stretch) second domain: MCP file-ops tasks — or skip and deepen analysis |
| 8 | Writeup: README-as-paper (method, curves, ablation table, hacking gallery, limitations), package env on PyPI, blog post |

## What you'll learn (new vs day job)
- GRPO mechanics (group-relative advantage, no critic) beyond calling a trainer — cemented by the from-scratch reimplementation.
- Reward/environment design and verifier engineering — the actual bottleneck skill in agentic RL teams.
- Multi-turn credit assignment tradeoffs, empirically.
- Rigorous experiment discipline: seeds, ablations, confidence intervals, honest baselines.

## Proof artifacts
1. Success-rate table: prompted baseline vs RL-trained, held-out tasks, 3 seeds with variance, JA/EN split.
2. Training curves + ablation table (shaping on/off, group size, turn limit).
3. **Reward hacking gallery** — annotated real episodes, before/after fixes.
4. `pip install toolwright-rl` — reusable environment others can train against (OSS credibility play).
5. English blog post: "What GRPO taught my 1.5B model about SQL — and how it cheated first."

## Budget & risks
- **Budget:** 24GB GPU handles 1.5B GRPO+LoRA locally; ~$50–100 RunPod (A100) if you want 3B or faster iteration.
- **Risk 1:** RL doesn't beat the strong baseline at 1.5B. Mitigation: pick task difficulty so baseline lands at 30–60% success (headroom by design); if it still doesn't, the honest negative-result analysis is itself publishable and senior.
- **Risk 2:** Training instability eats weeks. Mitigation: freeze on TRL defaults first, change one variable at a time, log everything (reuse your LangFuse habits).
- **Risk 3:** Verifier bugs discovered late. Mitigation: week-2 hand-audit of 100 episodes before any training.

## Interview talking points this generates
- "How would you set up RL for a tool-using agent?" — you built the whole loop, including the parts that went wrong.
- "How do you prevent reward hacking?" — concrete war stories with fixes, not theory.
- "PPO vs DPO vs GRPO?" — you've now run all three families and can compare from experience.
