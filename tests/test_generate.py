"""Tests for stratdiv.generate, using a fake backend (no GPU or vLLM needed)."""

import json
import logging

import pytest

from stratdiv.data.harp import Problem
from stratdiv.generate.backends import Completion
from stratdiv.generate.prompts import (
    MATH_INSTRUCTION,
    chat_messages,
    exemplar_pool,
    fewshot_prompt,
    pick_exemplars,
    stable_seed,
)
from stratdiv.generate.run import RunConfig, load_completed, run, select_problems
from stratdiv.generate.sampling import PRESETS, GenParams, SamplingSpec

logging.getLogger("math_verify").setLevel(logging.ERROR)


def make_problem(i, subject="algebra", answer="$7$", n_solutions=2, solution_len=50, level=2, figure=False):
    return Problem(
        uid=f"2020_AMC_8_{i}",
        problem=f"What is problem {i}?" + (" [asy] draw((0,0)--(1,1)); [/asy]" if figure else ""),
        answer=answer,
        level=level,
        subject=subject,
        year=2020,
        term=None,
        contest="AMC_8",
        number=i,
        solutions=tuple("s" * solution_len for _ in range(n_solutions)),
    )


class FakeBackend:
    """Returns responder(prompt, params, j) for sample j; records every call."""

    name = "fake"

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def render_chat(self, messages, *, enable_thinking):
        return f"<chat think={enable_thinking}>" + messages[0]["content"]

    def generate(self, prompts, params):
        self.calls.append((list(prompts), list(params)))
        return [[self.responder(prompt, p, j) for j in range(p.n)] for prompt, p in zip(prompts, params)]


def think_responder(prompt, params, j):
    # even samples right, odd samples wrong
    return Completion(f"...</think> so \\boxed{{{7 if j % 2 == 0 else 8}}}", "stop", 10)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# --------------------------------------------------------------------------- sampling


def test_presets_match_qwen35_card():
    assert PRESETS["qwen35_think"] == SamplingSpec(1.0, 0.95, 20, 0.0, 1.5, 1.0)
    assert PRESETS["qwen35_nothink"] == SamplingSpec(1.0, 1.0, 20, 0.0, 2.0, 1.0)
    assert PRESETS["native"] == SamplingSpec(1.0, 1.0, None, 0.0, 0.0, 1.0)


def test_vllm_kwargs_leave_out_disabled_options():
    kwargs = GenParams(n=4, seed=1, sampling=PRESETS["native"], max_tokens=100).to_vllm_kwargs()
    assert "top_k" not in kwargs and "stop" not in kwargs and "logprobs" not in kwargs
    kwargs = GenParams(4, 1, PRESETS["qwen35_think"], 100, stop=("\nProblem:",), logprobs=True).to_vllm_kwargs()
    assert kwargs["top_k"] == 20 and kwargs["stop"] == ["\nProblem:"] and kwargs["logprobs"] == 0


# --------------------------------------------------------------------------- prompts


def test_stable_seed_is_deterministic():
    assert stable_seed(0, "a", 1) == stable_seed(0, "a", 1)
    assert stable_seed(0, "a", 1) != stable_seed(0, "a", 2)


def test_chat_messages_carry_the_math_instruction():
    (msg,) = chat_messages(make_problem(1))
    assert msg["role"] == "user" and msg["content"].endswith(MATH_INSTRUCTION)


def test_fewshot_prompt_shape():
    target, ex = make_problem(1), make_problem(2, subject="geometry", answer="$\\frac{1}{2}$")
    prompt = fewshot_prompt(target, [ex])
    assert "The final answer is $\\boxed{\\frac{1}{2}}$." in prompt  # outer $ stripped inside the box
    assert prompt.endswith("Problem:\nWhat is problem 1?\n\nSolution:\n")


def test_pick_exemplars_off_subject_deterministic_and_rotating():
    target = make_problem(0, subject="algebra")
    pool = [make_problem(i, subject="algebra" if i < 5 else "geometry") for i in range(1, 30)]
    a = pick_exemplars(target, pool, k=4, rotation=0, seed=0)
    assert all(e.subject == "geometry" for e in a)
    assert a == pick_exemplars(target, pool, k=4, rotation=0, seed=0)
    assert a != pick_exemplars(target, pool, k=4, rotation=1, seed=0)
    with pytest.raises(ValueError, match="off-subject"):
        pick_exemplars(target, pool[:6], k=4, rotation=0, seed=0)


def test_exemplar_pool_filters():
    probs = [
        make_problem(1),
        make_problem(2, solution_len=5000),
        make_problem(3),
        make_problem(4),
        make_problem(5, figure=True),
    ]
    pool = exemplar_pool(probs, verifiable={p.uid for p in probs} - {probs[3].uid}, exclude={probs[0].uid})
    # 1 excluded, 2 too long, 4 not verifiable, 5 has a figure
    assert [p.uid for p in pool] == [probs[2].uid]


# --------------------------------------------------------------------------- run


def test_think_run_writes_verified_samples(tmp_path):
    problems = [make_problem(1), make_problem(2)]
    backend = FakeBackend(think_responder)
    cfg = RunConfig(model="m", mode="think", preset="qwen35_think", out_dir=tmp_path / "r", n=4)
    statuses = run(cfg, problems, backend)

    assert statuses == {"correct": 4, "incorrect": 4}
    samples = read_jsonl(tmp_path / "r" / "samples.jsonl")
    assert [(s["uid"], s["sample_idx"]) for s in samples] == [(p.uid, i) for p in problems for i in range(4)]
    assert samples[0]["status"] == "correct" and samples[0]["extracted"] == "7"
    prompts = read_jsonl(tmp_path / "r" / "prompts.jsonl")
    assert prompts[0]["prompt"].startswith("<chat think=True>")
    assert {p["prompt_sha1"] for p in prompts} == {s["prompt_sha1"] for s in samples}
    _, params = backend.calls[0]
    assert params[0].sampling == PRESETS["qwen35_think"] and params[0].n == 4
    assert params[0].seed != params[1].seed  # per-problem seeds
    manifest = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert manifest["config"]["mode"] == "think" and len(manifest["starts"]) == 1


def test_think_mode_without_closing_tag_is_unfinished(tmp_path):
    backend = FakeBackend(lambda prompt, p, j: Completion("still thinking \\boxed{7}", "stop", 5))
    cfg = RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=2)
    assert run(cfg, [make_problem(1)], backend) == {"unfinished": 2}


def test_truncated_generation_is_unfinished(tmp_path):
    backend = FakeBackend(lambda prompt, p, j: Completion("</think> \\boxed{7}", "length", 5))
    cfg = RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=2)
    assert run(cfg, [make_problem(1)], backend) == {"unfinished": 2}


def test_nothink_mode_grades_whole_response(tmp_path):
    backend = FakeBackend(lambda prompt, p, j: Completion("easy: \\boxed{7}", "stop", 5))
    cfg = RunConfig(model="m", mode="nothink", preset="qwen35_nothink", out_dir=tmp_path / "r", n=2)
    assert run(cfg, [make_problem(1)], backend) == {"correct": 2}
    assert backend.calls[0][0][0].startswith("<chat think=False>")


def test_base_fewshot_rotations(tmp_path):
    target = make_problem(0, subject="algebra")
    pool = [make_problem(i, subject="geometry") for i in range(1, 20)]
    backend = FakeBackend(lambda prompt, p, j: Completion(" \\boxed{7}", "stop", 5))
    cfg = RunConfig(model="m", mode="base_fewshot", preset="native", out_dir=tmp_path / "r", n=8, rotations=4, shots=2)
    run(cfg, [target], backend, exemplars=pool)

    prompts, params = backend.calls[0]
    assert len(prompts) == 4 and len(set(prompts)) == 4  # 4 different example sets
    assert all(p.n == 2 and p.stop == ("\nProblem:",) for p in params)
    samples = read_jsonl(tmp_path / "r" / "samples.jsonl")
    assert [s["sample_idx"] for s in samples] == list(range(8))
    assert [s["rotation"] for s in samples] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert all(len(p["exemplar_uids"]) == 2 for p in read_jsonl(tmp_path / "r" / "prompts.jsonl"))


def test_base_fewshot_requires_divisible_n(tmp_path):
    cfg = RunConfig(model="m", mode="base_fewshot", preset="native", out_dir=tmp_path, n=6, rotations=4)
    with pytest.raises(ValueError, match="divisible"):
        cfg.validate()


def test_resume_skips_done_problems(tmp_path):
    problems = [make_problem(1), make_problem(2)]
    cfg = RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=3)
    run(cfg, problems, FakeBackend(think_responder))
    again = FakeBackend(think_responder)
    assert run(cfg, problems, again) == {}
    assert again.calls == []
    assert len(json.loads((tmp_path / "r" / "manifest.json").read_text())["starts"]) == 2


def test_resume_repairs_a_crash_mid_write(tmp_path):
    problems = [make_problem(1), make_problem(2)]
    cfg = RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=3)
    run(cfg, problems, FakeBackend(think_responder))
    samples_path = tmp_path / "r" / "samples.jsonl"
    lines = samples_path.read_text().splitlines()
    samples_path.write_text("\n".join(lines[:-1]) + '\n{"uid": "half-writ')  # problem 2 partial + garbage line

    assert load_completed(samples_path, 3) == {problems[0].uid}
    assert len(samples_path.read_text().splitlines()) == 3  # only problem 1 kept
    backend = FakeBackend(think_responder)
    run(cfg, problems, backend)
    assert len(backend.calls[0][0]) == 1  # only problem 2 regenerated
    samples = read_jsonl(samples_path)
    assert sorted((s["uid"], s["sample_idx"]) for s in samples) == [(p.uid, i) for p in problems for i in range(3)]


def test_resume_with_different_config_is_refused(tmp_path):
    problems = [make_problem(1)]
    run(RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=2), problems, FakeBackend(think_responder))
    with pytest.raises(ValueError, match="different config"):
        run(RunConfig(model="m", mode="think", preset="qwen35_think", out_dir=tmp_path / "r", n=2), problems, FakeBackend(think_responder))
    with pytest.raises(ValueError, match="different config"):
        run(RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=2), problems + [make_problem(2)], FakeBackend(think_responder))


def test_backend_returning_wrong_count_fails(tmp_path):
    class Short(FakeBackend):
        def generate(self, prompts, params):
            return [[Completion("x", "stop", 1)] for _ in prompts]

    cfg = RunConfig(model="m", mode="think", preset="native", out_dir=tmp_path / "r", n=3)
    with pytest.raises(RuntimeError, match="asked for 3"):
        run(cfg, [make_problem(1)], Short(None))


# --------------------------------------------------------------------------- select_problems


def test_select_problems():
    probs = [make_problem(i, n_solutions=1 if i == 0 else 2, level=1 + i % 3) for i in range(10)]
    verifiable = {p.uid for p in probs} - {probs[1].uid}
    picked = select_problems(probs, verifiable, min_solutions=2, limit=5, select_seed=3)
    assert len(picked) == 5 and probs[0] not in picked and probs[1] not in picked
    assert picked == select_problems(probs, verifiable, min_solutions=2, limit=5, select_seed=3)
    assert all(p.level == 2 for p in select_problems(probs, verifiable, levels=[2]))
    assert select_problems(probs, verifiable, uids=[probs[3].uid, probs[2].uid]) == [probs[3], probs[2]]
    with pytest.raises(ValueError, match="unverifiable"):
        select_problems(probs, verifiable, uids=[probs[1].uid])


def test_select_problems_excludes_figures_by_default():
    probs = [make_problem(1), make_problem(2, figure=True)]
    everything = {p.uid for p in probs}
    assert probs[1].has_figure and not probs[0].has_figure
    assert select_problems(probs, everything) == [probs[0]]
    assert len(select_problems(probs, everything, include_figures=True)) == 2
