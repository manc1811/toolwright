"""A chat policy backed by a Hugging Face transformers model (CUDA, Apple MPS or CPU).

This is the generation path for evaluation, on the Mac and on the GPU server alike, so
a baseline number and an RL number for the same model come from the same code. It
needs the ``[train]`` extra (torch, transformers, peft). Nothing here is CUDA-only.

Decoding is greedy by default, so a run is repeatable on the same hardware and
software. (Floating-point kernels differ between MPS and CUDA, so numbers from the two
are not expected to match token for token; record the device with every run.)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria

FENCE = "```"


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str, requested: str = "auto") -> torch.dtype:
    if requested != "auto":
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
            requested
        ]
    return torch.float32 if device == "cpu" else torch.bfloat16


class StopAfterToolCall(StoppingCriteria):
    """Stop once the reply contains a complete fenced block (two fence markers).

    Everything after the closing fence would be ignored by the parser anyway, so this
    only saves time. It checks the decoded text only when a backtick was generated.
    """

    def __init__(self, tokenizer: Any, prompt_length: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(
        self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        done = []
        for row in input_ids:
            last = self.tokenizer.decode(row[-1:])
            if "`" not in last:
                done.append(False)
                continue
            text = self.tokenizer.decode(row[self.prompt_length :], skip_special_tokens=True)
            done.append(text.count(FENCE) >= 2)
        return torch.tensor(done, device=input_ids.device)


@dataclass
class GenerationStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    max_prompt_tokens: int = 0

    def snapshot(self) -> dict[str, float]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2),
            "max_prompt_tokens": self.max_prompt_tokens,
        }


class HFChatPolicy:
    """Chat messages in, the model's reply out. Satisfies ``toolwright_rl``'s ``Policy``."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str | None = None,
        adapter: str | None = None,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device, dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model: Any = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=self.dtype
        )
        if adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = model.to(self.device).eval()
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.seed = seed
        self.stats = GenerationStats()

    def __call__(self, messages: list[dict[str, str]]) -> str:
        encoded: Any = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        inputs: dict[str, torch.Tensor] = {k: v.to(self.device) for k, v in encoded.items()}
        prompt_length = int(inputs["input_ids"].shape[1])
        sampling: dict[str, Any] = (
            {"do_sample": True, "temperature": self.temperature, "top_p": 1.0}
            if self.temperature > 0
            else {"do_sample": False}
        )
        if self.temperature > 0:
            torch.manual_seed(self.seed + self.stats.calls)
        started = time.time()
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                stopping_criteria=[StopAfterToolCall(self.tokenizer, prompt_length)],
                pad_token_id=self.tokenizer.eos_token_id,
                **sampling,
            )
        new_tokens = output[0, prompt_length:]
        elapsed = time.time() - started
        self.stats.calls += 1
        self.stats.prompt_tokens += prompt_length
        self.stats.completion_tokens += int(new_tokens.shape[0])
        self.stats.seconds += elapsed
        self.stats.max_prompt_tokens = max(self.stats.max_prompt_tokens, prompt_length)
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
