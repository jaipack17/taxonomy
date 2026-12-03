"""Inference backends.

The experiment driver (run.py) only talks to the small `Backend` interface:
  - render_chat: turn chat messages into the exact prompt string;
  - generate: sample n completions per prompt.
Because of that, everything except the model call can be tested on a laptop
with a fake backend, and swapping vLLM for SGLang later touches only this file.

`VLLMBackend` uses vLLM's offline engine (`vllm.LLM`): one process loads the
model and runs batches of prompts, with no server needed. vLLM is imported
inside the class because it is only installed on the GPU node.
NOTE: VLLMBackend has NOT been run yet. It is written against vLLM's
documented offline API and must be smoke-tested on the node first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from stratdiv.generate.sampling import GenParams


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str | None  # "stop" (finished normally) or "length" (hit max_tokens)
    n_tokens: int
    cumulative_logprob: float | None = None  # only when GenParams.logprobs=True


class Backend(Protocol):
    name: str

    def render_chat(self, messages: list[dict], *, enable_thinking: bool) -> str: ...

    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> list[list[Completion]]: ...


class VLLMBackend:
    def __init__(self, model: str, *, seed: int = 0, **engine_kwargs):
        from vllm import LLM  # only available on the GPU node

        self.name = f"vllm:{model}"
        self.llm = LLM(model=model, seed=seed, **engine_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def render_chat(self, messages: list[dict], *, enable_thinking: bool) -> str:
        # Qwen3.5's template reads `enable_thinking`: True -> prompt ends with "<think>\n";
        # False -> prompt ends with an empty "<think>\n\n</think>\n\n" block.
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )

    def generate(self, prompts: Sequence[str], params: Sequence[GenParams]) -> list[list[Completion]]:
        from vllm import SamplingParams

        sampling = [SamplingParams(**p.to_vllm_kwargs()) for p in params]
        outputs = self.llm.generate(list(prompts), sampling, use_tqdm=True)
        return [
            [
                Completion(
                    text=c.text,
                    finish_reason=c.finish_reason,
                    n_tokens=len(c.token_ids),
                    cumulative_logprob=c.cumulative_logprob if p.logprobs else None,
                )
                for c in out.outputs
            ]
            for out, p in zip(outputs, params)
        ]
