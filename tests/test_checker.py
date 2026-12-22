"""Behavioral checks for retrieval, conflict rules, reporting and the CLI."""

import json
from pathlib import Path

import pytest

from checker import check, classify, main, split_sentences

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize(
    "score, expected",
    [(0, "unsupported"), (0.29999, "unsupported"), (0.30, "uncertain"),
     (0.54999, "uncertain"), (0.55, "supported"), (1, "supported")],
)
def test_thresholds(score: float, expected: str) -> None:
    assert classify(score) == expected


def test_split_preserves_punctuation_decimals_and_unterminated_lines() -> None:
    text = 'Dr. Rao said "It rose 2.5%!" Is it final?\nYes\n\nAnother claim'
    assert split_sentences(text) == [
        'Dr. Rao said "It rose 2.5%!"', "Is it final?", "Yes", "Another claim"
    ]


def test_sentence_ending_in_a_single_letter() -> None:
    assert split_sentences("Use plan A. Avoid plan B.") == ["Use plan A.", "Avoid plan B."]


@pytest.mark.parametrize("partial", ["2025", "March", "March 2025", "14 March"])
def test_date_can_be_less_specific(partial: str) -> None:
    source = "The ferry service began in the harbour on 14 March 2025."
    item = check(source, f"The ferry service began in the harbour in {partial}.").claims[0]
    assert item.verdict == "supported"
    assert not item.reasons


def test_month_only_replacement_is_a_date_mismatch() -> None:
    item = check("The event starts in March.", "The event starts in April.").claims[0]
    assert item.verdict == "unsupported"
    assert item.reasons[0].startswith("Date mismatch")


def test_best_evidence_is_verbatim_and_one_based() -> None:
    report = check("Rain fell.  Boats sail today! Birds fly.", "Boats sail today.")
    item = report.claims[0]
    assert (item.source_id, item.evidence) == (2, "Boats sail today!")
    assert item.score == pytest.approx(1)
    assert report.groundedness_pct == 100


def test_no_overlap_reports_tie_instead_of_inventing_evidence() -> None:
    item = check("Birds fly. Fish swim.", "Robots dance.").claims[0]
    assert (item.source_id, item.score, item.verdict) == (1, 0, "unsupported")
    assert "tied" in item.reasons[0]


def test_novel_terms_are_penalized_and_other_claims_do_not_change_scores() -> None:
    source, claim = "Cats sleep.", "Cats sleep under blankets."
    item = check(source, claim).claims[0]
    assert 0 < item.score < 1
    assert check(source, claim + " Cats read books.").claims[0] == item


@pytest.mark.parametrize(
    "original, changed, kind",
    [("14", "18", "Number"), ("3.5%", "3.6%", "Number"),
     ("$5 million", "$5 billion", "Number"), ("2025", "2024", "Date"),
     ("2025-01-02", "2025-02-01", "Date"), ("May 1, 2024", "May 2, 2024", "Date"),
     ("New Delhi", "New York", "Entity"), ("NASA", "ISRO", "Entity")],
)
def test_high_similarity_replacement(original: str, changed: str, kind: str) -> None:
    source = f"The annual review team recorded {original} in the official public report."
    item = check(source, source.replace(original, changed)).claims[0]
    assert item.base_verdict == "supported"
    assert item.verdict == "unsupported"
    assert item.reasons[0].startswith(kind + " mismatch")


@pytest.mark.parametrize(
    "original, equivalent",
    [("1,200", "1200"), ("12.50%", "12.5 percent"), ("7.00", "7"),
     ("March 4, 2025", "4 March 2025"), ("2025-03-04", "Mar 4th, 2025")],
)
def test_formatting_is_not_a_conflict(original: str, equivalent: str) -> None:
    source = f"The ledger entry was {original}."
    item = check(source, source.replace(original, equivalent)).claims[0]
    assert item.score == pytest.approx(1)
    assert item.verdict == "supported"
    assert not item.reasons


@pytest.mark.parametrize("negative", ["does not", "doesn't", "doesn’t", "never"])
def test_negation_works_in_both_directions(negative: str) -> None:
    positive = "The plan does include an annual checkup."
    opposite = positive.replace("does", negative)
    for source, claim in [(positive, opposite), (opposite, positive)]:
        item = check(source, claim).claims[0]
        assert item.verdict == "unsupported"
        assert "Negation mismatch" in item.reasons[0]
    assert check(opposite, opposite).claims[0].verdict == "supported"


def test_extra_detail_without_replacement_caps_at_uncertain() -> None:
    item = check("The bus runs daily.", "The bus runs daily in Pune.").claims[0]
    assert item.base_verdict == "supported"
    assert item.verdict == "uncertain"
    assert "Pune" in item.reasons[0]


def test_reversed_roles_require_review() -> None:
    item = check("Alice hired Bob.", "Bob hired Alice.").claims[0]
    assert item.score == pytest.approx(1)
    assert item.verdict == "uncertain"
    assert "order" in item.reasons[0]


def test_multiple_conflicts_are_visible() -> None:
    item = check("Ravi bought 10 books in 2023.", "Mira bought 11 books in 2024.").claims[0]
    assert len(item.reasons) == 3
    assert item.verdict == "unsupported"


@pytest.mark.parametrize("source, answer", [("", "Hello."), ("Hello.", " \n...")])
def test_empty_input(source: str, answer: str) -> None:
    with pytest.raises(ValueError, match="no readable sentences"):
        check(source, answer)


@pytest.mark.parametrize(
    "example, expected, pct",
    [("supported", (3, 0, 0), 100), ("hallucinated", (1, 1, 3), 20),
     ("changed-number", (0, 0, 2), 0), ("negated", (0, 0, 1), 0)],
)
def test_json_examples(example: str, expected: tuple[int, ...], pct: int,
                       capsys: pytest.CaptureFixture[str]) -> None:
    main(["--source", str(EXAMPLES / "source.txt"),
          "--answer", str(EXAMPLES / f"{example}.txt"), "--json"])
    out = capsys.readouterr()
    assert not out.err
    data = json.loads(out.out)
    assert data["counts"] == dict(zip(["supported", "uncertain", "unsupported"], expected))
    assert data["groundedness_pct"] == pct
    assert len(data["claims"]) == sum(expected)


def test_text_cli_and_bom(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "input.txt"
    path.write_text("Café opens daily.", encoding="utf-8-sig")
    main(["--source", str(path), "--answer", str(path)])
    out = capsys.readouterr().out
    assert "Groundedness: 100%" in out
    assert 'Evidence [S1]: "Café opens daily."' in out


def test_missing_file_is_a_clean_cli_error(tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--source", str(tmp_path / "missing.txt"), "--answer", "answer.txt"])
    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "missing.txt" in output.err and "Traceback" not in output.err
