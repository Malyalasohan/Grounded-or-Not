"""Grounded or Not: rank sentence evidence and flag likely factual conflicts."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SUPPORTED = 0.55
UNCERTAIN = 0.30
LABELS = ("supported", "uncertain", "unsupported")


@dataclass(frozen=True)
class Finding:
    """A single claim with a one-based citation and its decision trail."""

    claim: str
    source_id: int
    evidence: str
    score: float
    base_verdict: str
    verdict: str
    reasons: list[str]


@dataclass(frozen=True)
class Report:
    """Results in answer order. Only supported claims count as grounded."""

    groundedness_pct: float
    counts: dict[str, int]
    claims: list[Finding]


BOUNDARY = re.compile(r"""[.!?]+["'”’)]*(?=\s|$)|\n+""")
ABBREVIATION = re.compile(r"\b(?:Dr|Mr|Ms|Mrs|Prof|Sr|Jr|e\.g|i\.e|(?:[A-Z]\.)+[A-Z])\.$")


def split_sentences(text: str) -> list[str]:
    """Split on punctuation or line breaks, preserving original quote text."""
    result = []
    start = 0
    for match in BOUNDARY.finditer(text):
        sentence = text[start:match.end()].strip()
        if match.group() == "." and ABBREVIATION.search(sentence):
            continue
        if re.search(r"\w", sentence):
            result.append(sentence)
        start = match.end()
    tail = text[start:].strip()
    if re.search(r"\w", tail):
        result.append(tail)
    return result


# Recognize dates before quantities so a changed year has only one explanation.
MONTHS = "January February March April May June July August September October November December".split()
MONTH_INDEX = {m[:3].lower(): i for i, m in enumerate(MONTHS, 1)}
MONTH = r"(?:" + "|".join(f"{m[:3]}(?:{m[3:]})?" for m in MONTHS) + r")"
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATE = re.compile(
    rf"\b(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{4}}"
    rf"|(?:{MONTH}\.? {DAY}|{DAY} {MONTH}\.?)(?:,? \d{{4}})?"
    rf"|{MONTH}\.? \d{{4}}|(?:19|20)\d{{2}}|(?-i:{MONTH}))\b", re.I,
)
NUMBER = re.compile(
    r"(?<!\w)[$€£₹]?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s*(?:%|percent\b|thousand\b|million\b|billion\b))?", re.I,
)
NEGATION = re.compile(
    r"\b(?:not(?!\s+only\b)|no|never|none|neither|nor|without|cannot)\b|n['’]t\b", re.I,
)
NAME = re.compile(r"\b[A-Z][\w-]*(?:[ \t]+[A-Z][\w-]*)*")
SKIP_NAMES = set(
    "A An The This That These Those I It Its They Their He She We Our In On At By From To "
    "After Before During For As Of With Without No Not Never However According Dr Mr Ms Mrs".split()
)


def date_key(match: re.Match[str]) -> str:
    """Unify English calendar dates and ISO dates. Leave ambiguous slash order intact."""
    value = match.group().lower()
    digits = re.findall(r"\d+", value)
    month = re.search(MONTH, value, re.I)
    if month:
        index = MONTH_INDEX[month[0][:3]]
        year = digits.pop() if digits and len(digits[-1]) == 4 else ""
        day = f"-{int(digits[0]):02}" if digits else ""
        return f"{year or 'XXXX'}-{index:02}{day}"
    if len(digits) == 3 and len(digits[0]) == 4:
        return f"{digits[0]}-{int(digits[1]):02}-{int(digits[2]):02}"
    return value


def number_key(match: re.Match[str]) -> str:
    """Normalize thousands separators, decimal padding and percentage spelling."""
    value = match.group().lower().replace(",", "").replace("percent", "%")
    value = re.sub(r"(\.\d*?)0+(?!\d)", r"\1", value)
    return re.sub(r"\.(?!\d)|\s+", "", value)


def entities(text: str) -> list[str]:
    """Extract likely proper names using capitalization, without an NER model."""
    names = []
    for match in NAME.finditer(DATE.sub(" ", text)):
        words = [w for w in match.group().split() if w not in SKIP_NAMES]
        if words:
            names.append(" ".join(words))
    return names


def tokens(text: str) -> list[str]:
    """Tokenize normalized text for retrieval while leaving the quote untouched."""
    text = DATE.sub(lambda m: date_key(m).removeprefix("XXXX-"), text)
    text = NUMBER.sub(number_key, text)
    return re.findall(r"\w+(?:\.\d+)?%?", text.casefold())


def best_matches(source: list[str], claims: list[str]) -> list[tuple[int, float]]:
    """Compute sparse cosine matches. Break score ties by earliest source position."""
    # A fixed vocabulary keeps novel claim terms in the cosine denominator.
    # Fit IDF on source alone so unrelated answers cannot change a claim's score.
    vocabulary = sorted({word for line in source + claims for word in tokens(line)})
    vectorizer = TfidfVectorizer(analyzer=tokens, vocabulary=vocabulary)
    evidence = vectorizer.fit_transform(source)
    answers = vectorizer.transform(claims)
    matches = []
    for row in answers:
        scores = cosine_similarity(row, evidence)[0]
        index = int(scores.argmax())
        matches.append((index, min(1.0, float(scores[index]))))
    return matches


def classify(score: float) -> str:
    """Apply thresholds to the unrounded cosine similarity."""
    if score >= SUPPORTED:
        return "supported"
    return "uncertain" if score >= UNCERTAIN else "unsupported"


def facts(text: str) -> dict[str, list[str]]:
    """Separate calendar references from numeric quantities and names."""
    return {
        "Date": [date_key(m) for m in DATE.finditer(text)],
        "Number": [number_key(m) for m in NUMBER.finditer(DATE.sub(" ", text))],
        "Entity": entities(text),
    }


def covers_date(known: str, asserted: str) -> bool:
    """Accept omitted date parts only when the evidence supplies the rest."""
    if asserted.startswith("XXXX-"):
        known = "XXXX" + known[4:] if re.match(r"^\d{4}-", known) else known
    return known == asserted or known.startswith(asserted + "-")


def describe(values: list[str]) -> str:
    """Spell out month and day when a date has no year."""
    def calendar_label(match: re.Match[str]) -> str:
        month, day = match.groups()
        return MONTHS[int(month) - 1] + (f" {int(day)}" if day else "")

    return re.sub(r"XXXX-(\d{2})(?:-(\d{2}))?", calendar_label, ", ".join(values))


def review(claim: str, evidence: str, base: str) -> tuple[str, list[str]]:
    """Downgrade conflicting facts, and mark unverifiable additions for review."""
    reasons = []
    conflict = False
    claim_cue, source_cue = NEGATION.search(claim), NEGATION.search(evidence)
    cue = claim_cue or source_cue
    if cue and not (claim_cue and source_cue):
        side = "claim" if claim_cue else "evidence"
        reasons.append(f"Negation mismatch: only the {side} contains a negative cue ({cue[0]}).")
        conflict = True

    source_facts = facts(evidence)
    for kind, asserted in facts(claim).items():
        known = source_facts[kind]
        added = [v for v in asserted if v not in known]
        if kind == "Date":
            added = [v for v in added if not any(covers_date(k, v) for k in known)]
        if kind == "Entity":
            # A capitalized word at the start of a claim can be lowercase in evidence.
            added = [v for v in added if not re.search(
                rf"(?<!\w){re.escape(v)}(?!\w)", evidence, re.I
            )]
        missing = [v for v in known if v not in asserted]
        if added and missing:
            reasons.append(f"{kind} mismatch: {describe(added)} vs {describe(missing)} in evidence.")
            conflict = True
        elif added:
            reasons.append(f"{kind} absent from evidence: {describe(added)}.")
        elif asserted != known and Counter(asserted) == Counter(known):
            reasons.append(f"{kind} order changed. Check which facts belong together.")
    if conflict or base == "unsupported":
        return "unsupported", reasons
    return ("uncertain" if reasons else base), reasons


def check(source: str, answer: str) -> Report:
    """Evaluate an answer against a source or reject an empty input."""
    sentences = split_sentences(source)
    claims = split_sentences(answer)
    if not sentences or not claims:
        raise ValueError(f"{'source' if not sentences else 'answer'} has no readable sentences")
    results = []
    for claim, (index, score) in zip(claims, best_matches(sentences, claims)):
        quote = sentences[index]
        base = classify(score)
        verdict, reasons = review(claim, quote, base)
        if score == 0:
            reasons = ["No shared terms. All source sentences tied at zero."]
        results.append(Finding(claim, index + 1, quote, score, base, verdict, reasons))
    totals = Counter(item.verdict for item in results)
    counts = {label: totals[label] for label in LABELS}
    return Report(round(100 * counts["supported"] / len(claims), 2), counts, results)


def render(report: Report) -> str:
    """Render a compact summary and an auditable citation for each decision."""
    total = len(report.claims)
    lines = [
        f"Groundedness: {report.groundedness_pct:g}% ({report.counts['supported']}/{total} supported)",
        "",
        "Verdict       Count    Share",
        "------------  -----  -------",
    ]
    for label, count in report.counts.items():
        lines.append(f"{label:<12}  {count:>5}  {count / total:>7.1%}")
    for i, item in enumerate(report.claims, 1):
        decision = item.verdict
        if item.base_verdict != item.verdict:
            decision = f"{item.base_verdict} -> {decision}"
        lines.extend([
            "",
            f"[{i}] {decision} | cosine {item.score:.4f}",
            f"  Claim: {item.claim}",
            f'  Evidence [S{item.source_id}]: "{item.evidence}"',
        ])
        lines.extend(f"  Reason: {reason}" for reason in item.reasons)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """Read UTF-8 files, writing a single report to stdout or errors to stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="reference text file")
    parser.add_argument("--answer", required=True, type=Path, help="answer text file")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    args = parser.parse_args(argv)
    try:
        report = check(
            args.source.read_text(encoding="utf-8-sig"),
            args.answer.read_text(encoding="utf-8-sig"),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), indent=2) if args.json else render(report))


if __name__ == "__main__":
    main()
