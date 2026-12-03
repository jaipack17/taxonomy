"""Sampling settings.

Sampling settings change measured diversity directly: top_k truncates the
distribution and presence_penalty pushes away from repeated tokens. So every
run records exactly which preset it used, and presets are named rather than
tuned ad hoc.

Presets:
- "native": the model's raw distribution (temperature 1, no truncation, no
  penalties). The fair setting for comparing diversity ACROSS models, since
  none of them get help from decoding tricks.
- "qwen35_think" / "qwen35_nothink": the Qwen3.5 model card's recommended
  settings for text tasks ("Best Practices", Qwen/Qwen3.5-0.8B README, read
  2026-12-03). They are the "as deployed" behaviour. The card notes that
  presence_penalty reduces endless repetition, a known problem for 0.8B in
  thinking mode.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SamplingSpec:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int | None = None  # None = disabled (no top-k truncation)
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0

    def as_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, SamplingSpec] = {
    "native": SamplingSpec(),
    # Card: "Thinking mode for text tasks: temperature=1.0, top_p=0.95, top_k=20,
    # min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0"
    "qwen35_think": SamplingSpec(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5),
    # Card: "Non-thinking mode for text tasks: temperature=1.0, top_p=1.00, top_k=20,
    # min_p=0.0, presence_penalty=2.0, repetition_penalty=1.0"
    "qwen35_nothink": SamplingSpec(temperature=1.0, top_p=1.0, top_k=20, min_p=0.0, presence_penalty=2.0),
}


@dataclass(frozen=True)
class GenParams:
    """Everything needed to sample `n` completions for one prompt."""

    n: int
    seed: int
    sampling: SamplingSpec
    max_tokens: int
    stop: tuple[str, ...] = ()
    logprobs: bool = False  # ask the engine for per-token logprobs (enables cumulative_logprob)

    def to_vllm_kwargs(self) -> dict:
        """Keyword arguments for vllm.SamplingParams. Options that are switched
        off (top_k=None, no stop strings, no logprobs) are left out so the
        engine uses its own "disabled" default instead of a magic value."""
        s = self.sampling
        kwargs = dict(
            n=self.n,
            seed=self.seed,
            max_tokens=self.max_tokens,
            temperature=s.temperature,
            top_p=s.top_p,
            min_p=s.min_p,
            presence_penalty=s.presence_penalty,
            repetition_penalty=s.repetition_penalty,
        )
        if s.top_k is not None:
            kwargs["top_k"] = s.top_k
        if self.stop:
            kwargs["stop"] = list(self.stop)
        if self.logprobs:
            kwargs["logprobs"] = 0  # 0 = only the sampled token's logprob
        return kwargs
