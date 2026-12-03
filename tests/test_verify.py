"""Tests for stratdiv.verify.answers."""

import logging

import pytest

from stratdiv.data.harp import DEFAULT_ZIP
from stratdiv.verify.answers import audit_gold, final_segment, last_boxed, verify_response

logging.getLogger("math_verify").setLevel(logging.ERROR)


# --------------------------------------------------------------------------- last_boxed


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so \\boxed{5}.", "5"),
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),  # nested braces
        ("first \\boxed{3}, corrected: \\boxed{5}", "5"),  # last box wins
        ("\\boxed {7}", "7"),  # space before brace
        ("\\fbox{9}", "9"),
        ("\\boxed{4} then \\boxed{\\frac{1}{", "4"),  # truncated last box -> previous complete one
        ("no box here", None),
    ],
)
def test_last_boxed(text, expected):
    assert last_boxed(text) == expected


# --------------------------------------------------------------------------- final_segment


def test_final_segment_takes_text_after_last_think_close():
    assert final_segment("<think>a</think>b</think>c", expect_thinking=True) == "c"


def test_final_segment_unfinished_thinking():
    # Opening tag may live in the prompt; without "</think>" thinking never ended.
    assert final_segment("still exploring \\boxed{3}", expect_thinking=True) is None


def test_final_segment_non_thinking_mode_uses_whole_response():
    assert final_segment("answer \\boxed{3}", expect_thinking=False) == "answer \\boxed{3}"


# --------------------------------------------------------------------------- verify_response


@pytest.mark.parametrize(
    "response, gold, status",
    [
        ("<think>...</think> The answer is \\boxed{\\frac{32}{3}}", "$10\\frac{2}{3}$", "correct"),
        ("<think>...</think> \\boxed{40/3}", "$13\\frac{1}{3}\\text{mph}$", "correct"),  # units in gold
        ("<think>...</think> \\boxed{8}", "$7$", "incorrect"),
        ("<think>...</think> The answer is 7.", "$7$", "no_answer"),  # must be boxed
        ("<think>...</think> \\boxed{}", "$7$", "no_answer"),
        ("<think>I keep thinking \\boxed{7}", "$7$", "unfinished"),
        # A box inside the thinking is exploration, never the graded answer:
        ("<think>maybe \\boxed{7}</think> final: \\boxed{8}", "$7$", "incorrect"),
        ("<think>maybe \\boxed{8}</think> final: \\boxed{7}", "$7$", "correct"),
    ],
)
def test_verify_response_thinking(response, gold, status):
    assert verify_response(response, gold, expect_thinking=True).status == status


def test_verify_response_reports_extracted_answer():
    result = verify_response("</think> \\boxed{\\frac{1}{2}}", "$\\frac12$", expect_thinking=True)
    assert result.correct and result.extracted == "\\frac{1}{2}"


def test_truncated_generation_is_unfinished_even_with_a_box():
    result = verify_response("</think> \\boxed{7}", "$7$", expect_thinking=True, truncated=True)
    assert result.status == "unfinished"


def test_non_thinking_mode():
    assert verify_response("so \\boxed{7}", "$7$", expect_thinking=False).correct


# --------------------------------------------------------------------------- audit_gold


@pytest.mark.parametrize(
    "gold, kind, verifiable",
    [
        ("$7$", "integer", True),
        ("$\\text{8072}$", "integer", True),  # unwrapped by normalize_gold, else a variable "8072"
        ("$\\text{ 0.29}$", "numeric", True),
        ("$34\\text{ mph}$", "integer", True),  # unit words are fine
        ("$\\textdollar 15$", "integer", True),
        ("$\\frac{\\sqrt{5}-1}{2}$", "numeric", True),
        ("$40\\%$", "numeric", True),
        ("$D$", "symbolic", False),  # option letter, parsed as variable d
        ("$\\frac{1}{2}l$", "symbolic", False),  # variable l would be misread as "litre"
        ("$y=100-5x-5x^{2}$", "symbolic", False),
        ("$(3,2)$", "structured", False),
        ("It is a negative number ending with a 5.", "text", False),
        ("$\\text{the square of the volume}$", "text", False),
        ("$5\\text{:}30\\text{ p.m.}$", "text", False),
    ],
)
def test_audit_gold_kinds(gold, kind, verifiable):
    audit = audit_gold(gold)
    assert (audit.kind, audit.verifiable) == (kind, verifiable)


def test_audit_catches_gold_that_accepts_wrong_answers():
    # oo + 1 == oo, so any "wrong" infinite answer would be accepted.
    audit = audit_gold("$\\infty$")
    assert not audit.rejects_wrong and not audit.verifiable


def test_audit_survives_huge_numbers():
    audit = audit_gold("$2001^{2002}$")  # > 4300 digits; sympy refuses to print it
    assert audit.error is not None and not audit.verifiable


@pytest.mark.skipif(not DEFAULT_ZIP.exists(), reason="real HARP zip not downloaded")
def test_real_harp_audit_counts():
    # Pinned on 2026-12-03 with math-verify 0.9.0. If this changes after a
    # math-verify upgrade, re-inspect the audit before accepting new numbers:
    # the verifier's behaviour changed.
    from stratdiv.data.harp import load_harp
    from stratdiv.verify.answers import audit_problems

    problems = load_harp()
    audits = audit_problems(problems)
    ok = {uid for uid, a in audits.items() if a.verifiable}
    assert len(ok) == 4180
    assert sum(1 for p in problems if p.uid in ok and p.num_solutions >= 2) == 2231
