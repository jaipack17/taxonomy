"""Sampling job: n solutions per problem from one model in one mode, verified as
they arrive, written to disk, and resumable after a crash.

Modes:
  think         post-trained model, chat template with enable_thinking=True
  nothink       post-trained model, chat template with enable_thinking=False
  base_fewshot  base model, plain-text few-shot prompt (see prompts.py)

Output folder <out_root>/<run name>/:
  manifest.json  the run's config, sampling values, and the problem-set hash,
                 plus one entry (time, package versions) per (re)start.
                 Resuming with a DIFFERENT config is refused, so one folder
                 never mixes two experiments.
  prompts.jsonl  one line per distinct prompt: prompt_sha1, uid, rotation,
                 exemplar uids, and the full prompt text exactly as the model saw it.
  samples.jsonl  one line per sample: uid, sample_idx, rotation, seed,
                 prompt_sha1, response, finish_reason, n_tokens,
                 cumulative_logprob, and the verifier's status + extracted answer.

Example (on the GPU node):
  uv run python -m stratdiv.generate.run --model Qwen/Qwen3.5-2B --mode think \\
      --preset qwen35_think --n 16 --levels 1 2 3 --limit 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Literal

from stratdiv.data.harp import Problem, load_harp
from stratdiv.generate.backends import Backend
from stratdiv.generate.prompts import (
    FEWSHOT_STOP,
    chat_messages,
    exemplar_pool,
    fewshot_prompt,
    pick_exemplars,
    stable_seed,
)
from stratdiv.generate.sampling import PRESETS, GenParams
from stratdiv.verify.answers import audit_problems, verify_response

Mode = Literal["think", "nothink", "base_fewshot"]
MODES: tuple[str, ...] = ("think", "nothink", "base_fewshot")
REPO_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger("stratdiv.generate")


@dataclass
class RunConfig:
    model: str
    mode: Mode
    preset: str
    out_dir: Path
    n: int = 64  # samples per problem
    max_tokens: int = 81920  # Qwen3.5 card: recommended max output length for competition math
    seed: int = 0
    shots: int = 4  # base_fewshot: examples per prompt
    rotations: int = 4  # base_fewshot: distinct example sets per problem (n must divide evenly)
    chunk_problems: int = 32  # problems per engine call (results are saved after each chunk)
    logprobs: bool = False

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.preset not in PRESETS:
            raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {self.preset!r}")
        if self.n < 1 or self.max_tokens < 1 or self.chunk_problems < 1:
            raise ValueError("n, max_tokens and chunk_problems must be >= 1")
        if self.mode == "base_fewshot" and (self.rotations < 1 or self.n % self.rotations):
            raise ValueError(f"n={self.n} must be divisible by rotations={self.rotations}")

    def as_json(self) -> dict:
        d = asdict(self)
        d["out_dir"] = str(self.out_dir)
        return d


@dataclass(frozen=True)
class PlannedRequest:
    """One prompt sent to the engine, producing samples first_sample_idx .. first_sample_idx + n - 1."""

    uid: str
    rotation: int
    first_sample_idx: int
    n: int
    seed: int
    prompt: str
    exemplar_uids: tuple[str, ...] = field(default=())


def _sha1(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def plan_requests(
    problems: Sequence[Problem], cfg: RunConfig, backend: Backend, exemplars: Sequence[Problem] | None
) -> list[PlannedRequest]:
    requests = []
    for p in problems:
        if cfg.mode == "base_fewshot":
            if exemplars is None:
                raise ValueError("base_fewshot mode needs an exemplar pool")
            per_rotation = cfg.n // cfg.rotations
            for r in range(cfg.rotations):
                ex = pick_exemplars(p, exemplars, k=cfg.shots, rotation=r, seed=cfg.seed)
                requests.append(
                    PlannedRequest(
                        uid=p.uid,
                        rotation=r,
                        first_sample_idx=r * per_rotation,
                        n=per_rotation,
                        seed=stable_seed(cfg.seed, p.uid, r),
                        prompt=fewshot_prompt(p, ex),
                        exemplar_uids=tuple(e.uid for e in ex),
                    )
                )
        else:
            prompt = backend.render_chat(chat_messages(p), enable_thinking=cfg.mode == "think")
            requests.append(PlannedRequest(p.uid, 0, 0, cfg.n, stable_seed(cfg.seed, p.uid, 0), prompt))
    return requests


def load_completed(samples_path: Path, n: int) -> set[str]:
    """Problem uids whose n samples are all on disk.

    Also repairs the file after a crash: drops malformed lines (a half-written
    last line) and all records of problems with only some samples, so those
    problems get regenerated in full instead of being left half-done.
    """
    if not samples_path.exists():
        return set()
    by_uid: dict[str, dict[int, str]] = defaultdict(dict)
    damaged = False
    for line in samples_path.read_text().splitlines():
        try:
            rec = json.loads(line)
            by_uid[rec["uid"]][int(rec["sample_idx"])] = line
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            damaged = True
    done = {uid for uid, s in by_uid.items() if set(s) == set(range(n))}
    if damaged or len(done) != len(by_uid):
        kept = [by_uid[uid][i] for uid in sorted(done) for i in range(n)]
        tmp = samples_path.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(line + "\n" for line in kept))
        tmp.replace(samples_path)  # atomic swap: never leaves a half-written file
        log.warning("repaired %s: kept %d complete problems, dropped partial/damaged records", samples_path, len(done))
    return done


def _versions() -> dict:
    versions = {"python": platform.python_version()}
    for pkg in ("stratdiv", "math-verify", "vllm", "torch", "transformers"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _write_manifest(cfg: RunConfig, backend: Backend, problems: Sequence[Problem]) -> None:
    path = cfg.out_dir / "manifest.json"
    identity = {
        "config": cfg.as_json(),
        "sampling": PRESETS[cfg.preset].as_dict(),
        "backend": backend.name,
        "n_problems": len(problems),
        "problems_sha1": _sha1(",".join(sorted(p.uid for p in problems))),
    }
    start = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "versions": _versions(), "argv": sys.argv}
    if path.exists():
        manifest = json.loads(path.read_text())
        old = {k: manifest.get(k) for k in identity}
        if old != identity:
            raise ValueError(
                f"{cfg.out_dir} holds a run with a different config or problem set; use a new --name.\n"
                f"existing: {old}\nrequested: {identity}"
            )
        manifest["starts"].append(start)
    else:
        manifest = {**identity, "starts": [start]}
    path.write_text(json.dumps(manifest, indent=2))


def run(
    cfg: RunConfig,
    problems: Sequence[Problem],
    backend: Backend,
    *,
    exemplars: Sequence[Problem] | None = None,
) -> Counter:
    """Generate, verify and save samples for every problem not already done.
    Returns the count of verifier statuses for the samples generated in this call."""
    cfg.validate()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(cfg, backend, problems)
    samples_path = cfg.out_dir / "samples.jsonl"
    prompts_path = cfg.out_dir / "prompts.jsonl"

    done = load_completed(samples_path, cfg.n)
    todo = [p for p in problems if p.uid not in done]
    log.info("%d problems: %d already done, %d to generate", len(problems), len(done), len(todo))
    gold = {p.uid: p.answer for p in problems}
    base_params = GenParams(
        n=cfg.n,
        seed=cfg.seed,
        sampling=PRESETS[cfg.preset],
        max_tokens=cfg.max_tokens,
        stop=FEWSHOT_STOP if cfg.mode == "base_fewshot" else (),
        logprobs=cfg.logprobs,
    )

    statuses: Counter = Counter()
    for start in range(0, len(todo), cfg.chunk_problems):
        chunk = todo[start : start + cfg.chunk_problems]
        requests = plan_requests(chunk, cfg, backend, exemplars)
        results = backend.generate(
            [r.prompt for r in requests], [replace(base_params, n=r.n, seed=r.seed) for r in requests]
        )

        prompt_lines, sample_lines = [], []
        for req, completions in zip(requests, results, strict=True):
            if len(completions) != req.n:
                raise RuntimeError(f"{req.uid}: asked for {req.n} samples, backend returned {len(completions)}")
            sha = _sha1(req.prompt)
            prompt_lines.append(
                json.dumps(
                    {
                        "prompt_sha1": sha,
                        "uid": req.uid,
                        "rotation": req.rotation,
                        "exemplar_uids": list(req.exemplar_uids),
                        "prompt": req.prompt,
                    }
                )
            )
            for j, c in enumerate(completions):
                v = verify_response(
                    c.text, gold[req.uid], expect_thinking=cfg.mode == "think", truncated=c.finish_reason == "length"
                )
                statuses[v.status] += 1
                sample_lines.append(
                    json.dumps(
                        {
                            "uid": req.uid,
                            "sample_idx": req.first_sample_idx + j,
                            "rotation": req.rotation,
                            "seed": req.seed,
                            "prompt_sha1": sha,
                            "response": c.text,
                            "finish_reason": c.finish_reason,
                            "n_tokens": c.n_tokens,
                            "cumulative_logprob": c.cumulative_logprob,
                            "status": v.status,
                            "extracted": v.extracted,
                        }
                    )
                )

        # Prompts first, then samples, each flushed to disk. If the process dies
        # in between, load_completed() drops the incomplete problems on restart.
        # A duplicate prompt line is harmless (same sha1, same text).
        for path, lines in ((prompts_path, prompt_lines), (samples_path, sample_lines)):
            with path.open("a") as f:
                f.write("".join(line + "\n" for line in lines))
                f.flush()
                os.fsync(f.fileno())
        log.info("saved %d/%d problems; statuses so far: %s", start + len(chunk), len(todo), dict(statuses))
    return statuses


# --------------------------------------------------------------------------- CLI


def select_problems(
    problems: Sequence[Problem],
    verifiable: set[str],
    *,
    uids: Sequence[str] | None = None,
    min_solutions: int = 2,
    levels: Sequence[int] | None = None,
    subjects: Sequence[str] | None = None,
    limit: int | None = None,
    select_seed: int = 0,
    include_figures: bool = False,
) -> list[Problem]:
    """Problems for a run. Only problems with verifiable gold answers are allowed.

    With `uids`, take exactly those (in that order). Otherwise filter, sort by
    uid, shuffle with `select_seed`, and take the first `limit`. The result is
    a reproducible random subset. By default, problems with Asymptote figure
    code are left out, because text-only models would read raw drawing code.
    """
    by_uid = {p.uid: p for p in problems}
    if uids is not None:
        unknown = [u for u in uids if u not in by_uid]
        unverifiable = [u for u in uids if u in by_uid and u not in verifiable]
        if unknown or unverifiable:
            raise ValueError(f"unknown uids: {unknown[:5]}; unverifiable answers: {unverifiable[:5]}")
        return [by_uid[u] for u in uids]
    chosen = [
        p
        for p in problems
        if p.uid in verifiable
        and p.num_solutions >= min_solutions
        and (levels is None or p.level in levels)
        and (subjects is None or p.subject in subjects)
        and (include_figures or not p.has_figure)
    ]
    chosen.sort(key=lambda p: p.uid)
    random.Random(select_seed).shuffle(chosen)
    return chosen[:limit] if limit else chosen


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sample, verify and save solutions to HARP problems.")
    parser.add_argument("--model", required=True, help="Hugging Face model id, e.g. Qwen/Qwen3.5-2B")
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--preset", required=True, choices=sorted(PRESETS))
    parser.add_argument("--name", help="run folder name (default: derived from model/mode/preset/n/seed)")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "outputs" / "gen")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=81920)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shots", type=int, default=4)
    parser.add_argument("--rotations", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--logprobs", action="store_true")
    sel = parser.add_argument_group("problem selection")
    sel.add_argument("--uids-file", type=Path, help="file with one problem uid per line (overrides filters)")
    sel.add_argument("--min-solutions", type=int, default=2)
    sel.add_argument("--levels", type=int, nargs="+")
    sel.add_argument("--subjects", nargs="+")
    sel.add_argument("--limit", type=int)
    sel.add_argument("--select-seed", type=int, default=0)
    sel.add_argument("--include-figures", action="store_true", help="keep problems with [asy] figure code")
    eng = parser.add_argument_group("vLLM engine")
    eng.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    eng.add_argument("--gpu-mem", type=float, default=0.90, help="gpu_memory_utilization")
    eng.add_argument("--max-model-len", type=int, help="default: max-tokens + 8192 (room for the prompt)")
    eng.add_argument(
        "--engine-arg",
        action="append",
        default=[],
        metavar="KEY=JSON",
        help='extra vllm.LLM argument, e.g. --engine-arg enforce_eager=true (repeatable)',
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("math_verify").setLevel(logging.ERROR)

    all_problems = load_harp()
    verifiable = {uid for uid, a in audit_problems(all_problems).items() if a.verifiable}
    uids = args.uids_file.read_text().split() if args.uids_file else None
    problems = select_problems(
        all_problems,
        verifiable,
        uids=uids,
        min_solutions=args.min_solutions,
        levels=args.levels,
        subjects=args.subjects,
        limit=args.limit,
        select_seed=args.select_seed,
        include_figures=args.include_figures,
    )
    exemplars = None
    if args.mode == "base_fewshot":
        exemplars = exemplar_pool(all_problems, verifiable=verifiable, exclude={p.uid for p in problems})

    name = args.name or f"{args.model.split('/')[-1]}_{args.mode}_{args.preset}_n{args.n}_s{args.seed}"
    cfg = RunConfig(
        model=args.model,
        mode=args.mode,
        preset=args.preset,
        out_dir=args.out_root / name,
        n=args.n,
        max_tokens=args.max_tokens,
        seed=args.seed,
        shots=args.shots,
        rotations=args.rotations,
        chunk_problems=args.chunk,
        logprobs=args.logprobs,
    )
    cfg.validate()

    from stratdiv.generate.backends import VLLMBackend

    engine_kwargs = {k: json.loads(v) for k, v in (item.split("=", 1) for item in args.engine_arg)}
    backend = VLLMBackend(
        args.model,
        seed=args.seed,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len or args.max_tokens + 8192,
        **engine_kwargs,
    )
    statuses = run(cfg, problems, backend, exemplars=exemplars)
    total = sum(statuses.values())
    print(f"\n{cfg.out_dir}: generated {total} samples")
    for status, count in statuses.most_common():
        print(f"  {status:<11}{count:>8}  ({count / total:.1%})")


if __name__ == "__main__":
    main()
