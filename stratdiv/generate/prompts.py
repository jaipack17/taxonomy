"""Prompts for post-trained (chat) models and few-shot prompts for base models.

Post-trained models get one user message: the problem plus the Qwen3.5 card's
recommended math instruction. The chat template (applied by the backend) adds
the thinking on/off switch.

Base models can't follow chat instructions, so they get a plain-text few-shot
prompt: k solved example problems, then the target problem. The examples steer
the model's style, and possibly its STRATEGY. To keep that steering from
biasing the diversity measurement:
  - examples always come from a DIFFERENT subject than the target problem;
  - examples are never problems from the experiment's own pool;
  - each problem's samples are split across several "rotations", each with a
    different, deterministically chosen example set.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence

from stratdiv.data.harp import Problem

# Qwen3.5 model card, Best Practices 3 ("Math Problems").
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Base-model generations stop when the model starts writing the next example.
FEWSHOT_STOP = ("\nProblem:",)


def stable_seed(*parts: object) -> int:
    """Deterministic 31-bit seed from any values (Python's hash() is salted per process)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def chat_messages(problem: Problem) -> list[dict]:
    return [{"role": "user", "content": f"{problem.problem}\n\n{MATH_INSTRUCTION}"}]


def _unwrap_dollars(answer: str) -> str:
    answer = answer.strip()
    return answer[1:-1].strip() if answer.startswith("$") and answer.endswith("$") else answer


def format_exemplar(problem: Problem) -> str:
    """One solved example: the problem, its FIRST human solution, and the boxed answer."""
    return (
        f"Problem:\n{problem.problem}\n\n"
        f"Solution:\n{problem.solutions[0].strip()}\n"
        f"The final answer is $\\boxed{{{_unwrap_dollars(problem.answer)}}}$."
    )


def fewshot_prompt(problem: Problem, exemplars: Sequence[Problem]) -> str:
    blocks = [format_exemplar(e) for e in exemplars]
    blocks.append(f"Problem:\n{problem.problem}\n\nSolution:\n")
    return f"Solve each problem. {MATH_INSTRUCTION}\n\n" + "\n\n".join(blocks)


def exemplar_pool(
    problems: Sequence[Problem], *, verifiable: set[str], exclude: set[str], max_solution_chars: int = 700
) -> list[Problem]:
    """Candidate few-shot examples: verifiable answer, short first solution, no
    Asymptote figure code (in the problem or the solution), not in `exclude`.

    Short, figure-free examples keep the prompt small and readable. Sorted by
    uid so selection is reproducible no matter what order the input arrives in.
    """
    pool = [
        p
        for p in problems
        if p.uid in verifiable
        and p.uid not in exclude
        and len(p.solutions[0]) <= max_solution_chars
        and not p.has_figure
        and "[asy]" not in p.solutions[0]
    ]
    return sorted(pool, key=lambda p: p.uid)


def pick_exemplars(target: Problem, pool: Sequence[Problem], *, k: int, rotation: int, seed: int) -> list[Problem]:
    """k examples from subjects other than the target's, fixed by (seed, target, rotation)."""
    candidates = [p for p in pool if p.subject != target.subject and p.uid != target.uid]
    if len(candidates) < k:
        raise ValueError(f"only {len(candidates)} off-subject exemplars available for {target.uid}, need {k}")
    rng = random.Random(stable_seed(seed, target.uid, rotation))
    return rng.sample(candidates, k)
