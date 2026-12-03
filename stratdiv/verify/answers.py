"""Check final math answers with Math-Verify, and audit which gold answers are safe to check.

Two jobs:

1. `verify_response(response, gold, expect_thinking=...)` grades a model response.
   - Only the text AFTER the thinking block counts. A `\\boxed{}` written
     during exploration inside `<think>...</think>` is never graded.
   - The response must contain a `\\boxed{...}` answer. The LAST box is graded,
     so "\\boxed{3} ... actually \\boxed{5}" is graded as 5.
   - It returns a status ("correct" / "incorrect" / "no_answer" /
     "unfinished"), not just a bool. That way looping or truncated thinking
     (a known Qwen3.5-0.8B problem) can be told apart from wrong answers.

2. `audit_gold(answer)` decides whether a HARP gold answer can be checked
   automatically. It assigns a kind (integer, numeric, structured, symbolic,
   text, unparsed) and runs three checks:
     - the gold, boxed, verifies against itself;
     - sympy's own LaTeX rendering of the gold's value verifies against the gold;
     - a deliberately wrong value (gold + 1) is REJECTED. This catches golds
       that would accept anything.
   Only integer/numeric golds that pass all three checks enter the problem pool.
   This excludes option letters like "$D$" (parsed as the variable d),
   sentences ("It is a negative number ending with a 5."), and other answers
   where Math-Verify would quietly pull out the wrong thing.

Math-Verify details this depends on (read from math_verify 0.9.0 source):
- `verify(gold, pred)` is not symmetric: the gold goes first.
- Its timeouts use `signal.alarm`, which only works in a process's main thread.
  Run batch verification in separate processes, never in threads.

Run as a script to audit all HARP gold answers:
    uv run python -m stratdiv.verify.answers
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import sympy
from math_verify import LatexExtractionConfig, parse, verify

# Model answers: only look inside \boxed{...}, never fall back to "the last
# number in the text".
_PRED_CONFIG = [LatexExtractionConfig(boxed_match_priority=0, try_extract_without_anchor=False)]

Status = Literal["correct", "incorrect", "no_answer", "unfinished"]
GoldKind = Literal["integer", "numeric", "structured", "symbolic", "text", "unparsed"]

# Gold kinds whose answers are a single exact value we can check reliably.
VERIFIABLE_KINDS: frozenset[str] = frozenset({"integer", "numeric"})

# Words allowed inside \text{...} in a gold answer: units that Math-Verify strips.
# Any other word in \text{} means the answer is (partly) prose, so it is excluded.
_UNIT_WORDS = frozenset(
    """mph ft feet foot in inch inches cm m mm km mi mile miles meter meters metre metres
    yd yard yards unit units sq square cubic degree degrees deg dollar dollars cents cent
    sec second seconds min minute minutes hr hrs hour hours day days week weeks month months
    year years lb lbs pound pounds oz ounce ounces gallon gallons liter liters litre litres
    kg g gram grams""".split()
)
_TEXT_BLOCK = re.compile(r"\\(?:text|textrm|textbf|textit|mbox|mathrm)\s*\{([^{}]*)\}")
_SINGLE_MATH_SEGMENT = re.compile(r"^\s*\$[^$]+\$\s*$")
_BOXED = re.compile(r"\\(?:boxed|fbox)\s*\{")


# --------------------------------------------------------------------------- helpers


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) in `text`, with nested
    braces handled. Returns None if there is no complete box."""
    starts = [m.end() for m in _BOXED.finditer(text)]
    for start in reversed(starts):
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i]
        # unbalanced box (e.g. truncated output): try the previous one
    return None


def final_segment(response: str, *, expect_thinking: bool) -> str | None:
    """The part of a response that holds the final answer.

    - If the response contains "</think>", return the text after the LAST one.
    - Otherwise, in thinking mode, the model never finished thinking (it hit the
      token limit or looped), so return None.
      (Qwen chat templates may put the opening "<think>" in the prompt, so a
      missing opening tag in the response means nothing; only "</think>" counts.)
    - Otherwise, in non-thinking mode, the whole response is the answer.
    """
    if "</think>" in response:
        return response.rsplit("</think>", 1)[1]
    return None if expect_thinking else response


# A bare number wrapped in \text{...}, e.g. "$\text{ 26}$" (14 HARP golds).
_TEXT_NUMBER = re.compile(r"\\(?:text|textrm|mbox|mathrm)\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}")


def normalize_gold(answer: str) -> str:
    """Unwrap \\text{<number>} to <number>. Math-Verify otherwise parses
    "\\text{8072}" as a VARIABLE named "8072", not the number 8072."""
    return _TEXT_NUMBER.sub(r"\1", answer)


@lru_cache(maxsize=None)
def _parse_gold(answer: str) -> tuple:
    # Cached: each gold answer is checked against many model responses.
    return tuple(parse(normalize_gold(answer)))


def _parse_boxed(content: str) -> list:
    return parse("\\boxed{" + content + "}", extraction_config=_PRED_CONFIG)


def _sympy_value(parsed: Iterable) -> sympy.Basic | sympy.MatrixBase | None:
    """First real sympy object in a Math-Verify parse result (the rest are string fallbacks)."""
    for item in parsed:
        if isinstance(item, (sympy.Basic, sympy.MatrixBase)):
            return item
    return None


# --------------------------------------------------------------------------- grading


@dataclass(frozen=True)
class VerifyResult:
    status: Status
    extracted: str | None  # content of the graded \boxed{}, if any

    @property
    def correct(self) -> bool:
        return self.status == "correct"


def verify_response(response: str, gold: str, *, expect_thinking: bool, truncated: bool = False) -> VerifyResult:
    """Grade one model response against a gold answer.

    `truncated=True` means the generator stopped at its token limit
    (vLLM finish_reason == "length"). Such a response counts as "unfinished"
    even if it happens to contain a box, because the model never committed to
    a final answer.
    """
    if truncated:
        return VerifyResult("unfinished", None)
    segment = final_segment(response, expect_thinking=expect_thinking)
    if segment is None:
        return VerifyResult("unfinished", None)
    boxed = last_boxed(segment)
    if boxed is None or not boxed.strip():
        return VerifyResult("no_answer", None)
    ok = verify(list(_parse_gold(gold)), _parse_boxed(boxed))
    return VerifyResult("correct" if ok else "incorrect", boxed)


# --------------------------------------------------------------------------- gold audit


@dataclass(frozen=True)
class GoldAudit:
    kind: GoldKind
    value: str | None  # sympy value of the gold, as a string (for inspection)
    self_check: bool  # the boxed gold verifies against itself
    canonical_check: bool  # sympy's LaTeX for the value verifies against the gold
    rejects_wrong: bool  # a wrong value (gold + 1) is rejected
    error: str | None = None  # set if a check crashed (e.g. a gold with a >4300-digit value)

    @property
    def verifiable(self) -> bool:
        return (
            self.error is None
            and self.kind in VERIFIABLE_KINDS
            and self.self_check
            and self.canonical_check
            and self.rejects_wrong
        )


def _has_prose(answer: str) -> bool:
    """True if any \\text{...}-style block contains a word that isn't a unit."""
    for block in _TEXT_BLOCK.findall(answer):
        for word in re.findall(r"[A-Za-z]+", block):
            if word.lower() not in _UNIT_WORDS:
                return True
    return False


def _has_bare_letters(answer: str) -> bool:
    """True if a letter remains after removing \\text{...} blocks and LaTeX
    commands. A leftover letter is a variable or a unit written without \\text.
    Example: "$\\frac{1}{2}l$". Math-Verify reads the l as "litre" and drops
    it, so the gold would wrongly become 1/2."""
    stripped = _TEXT_BLOCK.sub(" ", answer)
    stripped = re.sub(r"\\[A-Za-z]+", " ", stripped)  # \frac, \sqrt, \pi, \cdot, \textdollar ...
    return re.search(r"[A-Za-z]", stripped) is not None


def _classify(answer: str, value) -> GoldKind:
    if not _SINGLE_MATH_SEGMENT.match(answer) or _has_prose(answer):
        return "text"
    if value is None:
        return "unparsed"
    if _has_bare_letters(answer):
        return "symbolic"
    if isinstance(value, (sympy.Tuple, sympy.Set, sympy.MatrixBase)):
        return "structured"
    if not isinstance(value, sympy.Expr) or value.free_symbols:
        return "symbolic"  # equations, option letters ("$D$" -> d), answers in variables
    if value.is_Integer:
        return "integer"
    if value.is_number:
        return "numeric"
    return "symbolic"


def audit_gold(answer: str) -> GoldAudit:
    gold = list(_parse_gold(answer))
    value = _sympy_value(gold)
    kind = _classify(answer, value)
    if value is None:
        return GoldAudit(kind, None, False, False, False)

    try:
        # The string Math-Verify extracted for the gold (second element), e.g. "11" from "$11$.$".
        gold_strings = [g for g in gold if isinstance(g, str)]
        self_src = gold_strings[0] if gold_strings else sympy.latex(value)
        self_check = verify(gold, _parse_boxed(self_src))
        canonical_check = verify(gold, _parse_boxed(sympy.latex(value)))

        rejects_wrong = True
        if isinstance(value, sympy.Expr) and value.is_number:
            wrong = sympy.latex(sympy.nsimplify(value) + 1)
            rejects_wrong = not verify(gold, _parse_boxed(wrong))
    except Exception as err:  # noqa: BLE001 - an audit records failures instead of stopping
        return GoldAudit(kind, None, False, False, False, error=f"{type(err).__name__}: {err}"[:200])

    return GoldAudit(kind, str(value)[:200], self_check, canonical_check, rejects_wrong)


def audit_problems(problems: Iterable) -> dict[str, GoldAudit]:
    """Audit every problem's `answer`; keyed by problem `uid`."""
    return {p.uid: audit_gold(p.answer) for p in problems}


def main(argv: Sequence[str] | None = None) -> None:
    from stratdiv.data.harp import DEFAULT_ZIP, load_harp

    parser = argparse.ArgumentParser(description="Audit HARP gold answers for automatic verifiability.")
    parser.add_argument("--path", default=DEFAULT_ZIP, help="path to HARP.jsonl.zip")
    parser.add_argument("--examples", type=int, default=6, help="examples to show per excluded group")
    args = parser.parse_args(argv)
    logging.getLogger("math_verify").setLevel(logging.ERROR)

    problems = load_harp(args.path)
    audits = audit_problems(problems)
    by_uid = {p.uid: p for p in problems}

    kinds = Counter(a.kind for a in audits.values())
    print(f"{len(problems)} gold answers by kind:")
    for kind, n in kinds.most_common():
        print(f"  {kind:<12}{n:>6}")

    ok = [uid for uid, a in audits.items() if a.verifiable]
    multi_ok = [uid for uid in ok if by_uid[uid].num_solutions >= 2]
    print(f"\nverifiable (kind in {sorted(VERIFIABLE_KINDS)} and all 3 checks pass): {len(ok)}")
    print(f"verifiable AND >=2 human solutions: {len(multi_ok)}")

    failed_checks = [uid for uid, a in audits.items() if a.kind in VERIFIABLE_KINDS and not a.verifiable]
    groups = {"integer/numeric but failed a check": failed_checks}
    for kind in ("symbolic", "structured", "text", "unparsed"):
        groups[f"excluded kind: {kind}"] = [uid for uid, a in audits.items() if a.kind == kind]
    for title, uids in groups.items():
        print(f"\n{title}: {len(uids)}")
        for uid in uids[: args.examples]:
            a = audits[uid]
            print(
                f"  {uid:<24} gold={by_uid[uid].answer!r:40.40} value={a.value!s:20.20}"
                f" self={a.self_check} canon={a.canonical_check} rejects_wrong={a.rejects_wrong}"
                + (f" error={a.error[:60]!r}" if a.error else "")
            )


if __name__ == "__main__":
    main()
