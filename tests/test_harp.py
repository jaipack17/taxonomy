"""Tests for stratdiv.data.harp.

Most tests build a tiny fake HARP zip, so they run without the real dataset.
The last test checks the real file's known counts and is skipped if the file
hasn't been downloaded.
"""

import json
import zipfile

import pytest

from stratdiv.data.harp import DEFAULT_ZIP, filter_problems, load_harp, parse_record, summarize


def make_record(number=1, n_solutions=1, **overrides):
    rec = {
        "year": "2019",
        "contest": "AMC_8",
        "number": number,
        "level": 2,
        "subject": "algebra",
        "multiple_choice_only": False,
        "problem": f"Problem {number}?",
        "answer": "42",
        "num_solutions": n_solutions,
    }
    for i in range(1, n_solutions + 1):
        rec[f"solution_{i}"] = f"solution text {i}"
    rec.update(overrides)
    return rec


def write_zip(tmp_path, records, member="HARP.jsonl"):
    path = tmp_path / "HARP.jsonl.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, "\n".join(json.dumps(r) for r in records) + "\n")
    return path


def test_solutions_sorted_numerically_not_alphabetically():
    # With 12 solutions, a string sort would give 1, 10, 11, 12, 2, ...
    problem = parse_record(make_record(n_solutions=12))
    assert problem.solutions == tuple(f"solution text {i}" for i in range(1, 13))
    assert problem.num_solutions == 12


def test_uid_and_types():
    problem = parse_record(make_record(number=25))
    assert problem.uid == "2019_AMC_8_25"
    assert (problem.year, problem.term, problem.number, problem.level) == (2019, None, 25, 2)


def test_fall_2021_sitting():
    # HARP stores the 2021 Fall AMC as year "2021_Fall".
    problem = parse_record(make_record(number=5, year="2021_Fall", contest="AMC_12A"))
    assert (problem.uid, problem.year, problem.term) == ("2021_Fall_AMC_12A_5", 2021, "Fall")


def test_unknown_year_format_rejected():
    with pytest.raises(ValueError, match="unrecognised year format"):
        parse_record(make_record(year="Spring 2021"))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"solution_2": None}, "empty or non-string"),
        ({"solution_2": "   "}, "empty or non-string"),
        ({"num_solutions": 3}, "num_solutions=3"),
        ({"subject": "calculus"}, "unknown subject"),
        ({"level": 7}, "outside 1..6"),
        ({"answer": ""}, "empty problem or answer"),
    ],
)
def test_bad_records_fail_loudly(overrides, message):
    with pytest.raises(ValueError, match=message):
        parse_record(make_record(n_solutions=2, **overrides))


def test_gap_in_solution_numbering_is_rejected():
    rec = make_record(n_solutions=1, num_solutions=2)
    rec["solution_3"] = "skipped solution_2"
    with pytest.raises(ValueError, match="not numbered 1..N"):
        parse_record(rec)


def test_load_from_zip_skips_blank_lines_and_macos_metadata(tmp_path):
    path = tmp_path / "HARP.jsonl.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("HARP.jsonl", json.dumps(make_record(1)) + "\n\n" + json.dumps(make_record(2)) + "\n")
        zf.writestr("__MACOSX/._HARP.jsonl", "junk")
    assert [p.uid for p in load_harp(path)] == ["2019_AMC_8_1", "2019_AMC_8_2"]


def test_duplicate_ids_rejected(tmp_path):
    path = write_zip(tmp_path, [make_record(1), make_record(1)])
    with pytest.raises(ValueError, match="duplicate"):
        load_harp(path)


def test_error_names_the_line(tmp_path):
    path = write_zip(tmp_path, [make_record(1), make_record(2, subject="bogus")])
    with pytest.raises(ValueError, match=r":2: .*unknown subject"):
        load_harp(path)


def test_missing_file_explains_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="aadityasingh/HARP"):
        load_harp(tmp_path / "nope.zip")


def test_filter_problems(tmp_path):
    problems = load_harp(
        write_zip(
            tmp_path,
            [
                make_record(1, n_solutions=1),
                make_record(2, n_solutions=3, level=4),
                make_record(3, n_solutions=2, subject="geometry"),
            ],
        )
    )
    assert [p.number for p in filter_problems(problems, min_solutions=2)] == [2, 3]
    assert [p.number for p in filter_problems(problems, min_solutions=2, levels=[4])] == [2]
    assert [p.number for p in filter_problems(problems, subjects=["geometry"])] == [3]


def test_summarize_mentions_counts(tmp_path):
    problems = load_harp(write_zip(tmp_path, [make_record(1, n_solutions=1), make_record(2, n_solutions=5)]))
    text = summarize(problems)
    assert "2 problems; 1 (50%) have >=2 human solutions" in text
    assert summarize([]) == "0 problems"


@pytest.mark.skipif(not DEFAULT_ZIP.exists(), reason="real HARP zip not downloaded")
def test_real_harp_counts():
    # Counts from the HARP README and from inspecting the downloaded file on 2026-12-03.
    problems = load_harp()
    assert len(problems) == 4780
    assert len(filter_problems(problems, min_solutions=2)) == 2384
    assert max(p.num_solutions for p in problems) == 14
    assert sum(p.term == "Fall" for p in problems) == 62
