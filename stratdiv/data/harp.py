"""Load the HARP math benchmark into validated, typed `Problem` records.

HARP (Yue et al., 2024; arXiv 2412.08819; github.com/aadityasingh/HARP) has
4,780 short-answer competition problems (AHSME/AMC/AIME, 1950-2024). Each
problem has one or more human-written solutions in fields `solution_1`,
`solution_2`, ... Problems with several solutions are our source of
"multi-strategy" problems, so this loader keeps every solution, in order.

The data is read straight from `HARP.jsonl.zip` and never extracted to disk.
The authors zip it on purpose to keep the problems out of plain-text web
crawls, which lowers the risk of future models training on them.

Run as a script to print dataset statistics:
    uv run python -m stratdiv.data.harp [--path ZIP] [--min-solutions N]
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# <repo>/data/raw/harp/HARP.jsonl.zip  (this file is <repo>/stratdiv/data/harp.py)
DEFAULT_ZIP = Path(__file__).resolve().parents[2] / "data" / "raw" / "harp" / "HARP.jsonl.zip"

# The six subject labels listed in the HARP README.
SUBJECTS = (
    "prealgebra",
    "algebra",
    "number_theory",
    "geometry",
    "counting_and_probability",
    "precalculus",
)
LEVELS = range(1, 7)  # HARP's six human-annotated difficulty levels

_SOLUTION_KEY = re.compile(r"^solution_(\d+)$")
# HARP's `year` field is usually "2019", but 2021 had two AMC sittings, so the
# Fall one is stored as "2021_Fall". Accept "<4 digits>" or "<4 digits>_<Term>".
_YEAR = re.compile(r"^(\d{4})(?:_([A-Za-z]+))?$")


@dataclass(frozen=True)
class Problem:
    """One HARP problem with all of its human solutions."""

    uid: str  # "<year field>_<contest>_<number>", e.g. "2019_AMC_8_25", "2021_Fall_AMC_12A_5"; unique
    problem: str  # problem statement (LaTeX)
    answer: str  # ground-truth final answer (LaTeX)
    level: int  # difficulty 1 (easiest) .. 6 (hardest)
    subject: str  # one of SUBJECTS
    year: int  # calendar year, e.g. 2021
    term: str | None  # "Fall" for the 2021 Fall AMC sitting, otherwise None
    contest: str  # e.g. "AMC_12A", "AIME_I"
    number: int  # problem number within the contest
    solutions: tuple[str, ...]  # human solutions, in order solution_1, solution_2, ...

    @property
    def num_solutions(self) -> int:
        return len(self.solutions)

    @property
    def has_figure(self) -> bool:
        """True if the problem embeds a figure as Asymptote code ("[asy] draw(...)").
        Text-only models see raw drawing code, and can read coordinates off it."""
        return "[asy]" in self.problem


def parse_record(rec: dict) -> Problem:
    """Turn one raw HARP JSON record into a `Problem`, checking it for consistency.

    Raises ValueError (naming the problem) if the record breaks an assumption
    later code relies on, so bad data fails loudly here instead of silently
    skewing strategy counts downstream.
    """
    uid = f"{rec['year']}_{rec['contest']}_{rec['number']}"
    year_match = _YEAR.match(str(rec["year"]))
    if not year_match:
        raise ValueError(f"{uid}: unrecognised year format {rec['year']!r}")

    # Collect solution_<n> fields and sort NUMERICALLY: a plain string sort
    # would put "solution_10" before "solution_2".
    numbered = []
    for key, text in rec.items():
        match = _SOLUTION_KEY.match(key)
        if match:
            numbered.append((int(match.group(1)), text))
    numbered.sort(key=lambda pair: pair[0])

    if [n for n, _ in numbered] != list(range(1, len(numbered) + 1)):
        raise ValueError(f"{uid}: solution fields are not numbered 1..N: {[n for n, _ in numbered]}")
    solutions = tuple(text for _, text in numbered)
    if not solutions:
        raise ValueError(f"{uid}: has no solutions")
    if any(not isinstance(s, str) or not s.strip() for s in solutions):
        raise ValueError(f"{uid}: has an empty or non-string solution")
    if "num_solutions" in rec and rec["num_solutions"] != len(solutions):
        raise ValueError(f"{uid}: num_solutions={rec['num_solutions']} but found {len(solutions)} solution fields")
    if rec["subject"] not in SUBJECTS:
        raise ValueError(f"{uid}: unknown subject {rec['subject']!r}")
    if int(rec["level"]) not in LEVELS:
        raise ValueError(f"{uid}: level {rec['level']} outside 1..6")
    if not str(rec["problem"]).strip() or not str(rec["answer"]).strip():
        raise ValueError(f"{uid}: empty problem or answer")

    return Problem(
        uid=uid,
        problem=rec["problem"],
        answer=rec["answer"],
        level=int(rec["level"]),
        subject=rec["subject"],
        year=int(year_match.group(1)),
        term=year_match.group(2),
        contest=rec["contest"],
        number=int(rec["number"]),
        solutions=solutions,
    )


def load_harp(path: str | Path = DEFAULT_ZIP) -> list[Problem]:
    """Read every problem from the HARP zip, in file order.

    The zip must contain exactly one `.jsonl` member (macOS `__MACOSX/`
    metadata entries are ignored).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download HARP.jsonl.zip from github.com/aadityasingh/HARP into data/raw/harp/."
        )
    with zipfile.ZipFile(path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX")]
        if len(members) != 1:
            raise ValueError(f"expected exactly one .jsonl in {path}, found {members}")
        raw = zf.read(members[0]).decode("utf-8")

    problems = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            problems.append(parse_record(json.loads(line)))
        except (json.JSONDecodeError, KeyError, ValueError) as err:
            raise ValueError(f"{path}:{line_no}: {err}") from err

    duplicates = [uid for uid, n in Counter(p.uid for p in problems).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate problem ids: {duplicates[:5]}")
    return problems


def filter_problems(
    problems: Iterable[Problem],
    *,
    min_solutions: int = 1,
    levels: Sequence[int] | None = None,
    subjects: Sequence[str] | None = None,
) -> list[Problem]:
    """Keep problems with at least `min_solutions` human solutions, optionally
    restricted to the given levels and/or subjects."""
    return [
        p
        for p in problems
        if p.num_solutions >= min_solutions
        and (levels is None or p.level in levels)
        and (subjects is None or p.subject in subjects)
    ]


def _percentiles(values: Sequence[int], qs: Sequence[float]) -> list[int]:
    ordered = sorted(values)
    return [ordered[min(len(ordered) - 1, int(q * len(ordered)))] for q in qs]


def summarize(problems: Sequence[Problem]) -> str:
    """Plain-text statistics: problems by level x number of human solutions,
    multi-solution problems by subject, and solution lengths."""
    if not problems:
        return "0 problems"
    lines = []
    multi = [p for p in problems if p.num_solutions >= 2]
    lines.append(f"{len(problems)} problems; {len(multi)} ({len(multi) / len(problems):.0%}) have >=2 human solutions\n")

    # Level x solution-count table. Buckets: 1, 2, 3, 4+.
    buckets = ("1", "2", "3", "4+")
    bucket_of = lambda n: buckets[min(n, 4) - 1]  # noqa: E731
    table = Counter((p.level, bucket_of(p.num_solutions)) for p in problems)
    lines.append("Problems by difficulty level x number of human solutions")
    lines.append(f"{'level':>6} " + " ".join(f"{b:>6}" for b in buckets) + f" {'total':>7} {'>=2':>6}")
    for level in LEVELS:
        row = [table[(level, b)] for b in buckets]
        lines.append(f"{level:>6} " + " ".join(f"{n:>6}" for n in row) + f" {sum(row):>7} {sum(row[1:]):>6}")

    lines.append("\nProblems with >=2 human solutions, by subject")
    by_subject = Counter(p.subject for p in multi)
    for subject in SUBJECTS:
        lines.append(f"  {subject:<26}{by_subject[subject]:>6}")

    lengths = [len(s) for p in problems for s in p.solutions]
    p10, p50, p90 = _percentiles(lengths, (0.1, 0.5, 0.9))
    lines.append(
        f"\nHuman solution length (characters): p10={p10} median={p50} p90={p90} max={max(lengths)}"
        f" (over {len(lengths)} solutions)"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print HARP dataset statistics.")
    parser.add_argument("--path", default=DEFAULT_ZIP, help="path to HARP.jsonl.zip")
    parser.add_argument("--min-solutions", type=int, default=1, help="only count problems with >= this many solutions")
    args = parser.parse_args(argv)
    problems = filter_problems(load_harp(args.path), min_solutions=args.min_solutions)
    print(summarize(problems))


if __name__ == "__main__":
    main()
