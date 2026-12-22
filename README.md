# Grounded or Not

An offline Python CLI for checking an answer against a supplied text. Every claim gets a verbatim source quote, a cosine similarity, and a verdict. If a factual check overrides the score, the report shows both decisions and the reason.

**Try the changed-number example first.** A ferry carrying 180 passengers sounds a lot like one carrying 120. The similarity is 0.8593, high enough for a baseline pass. The quantity check catches the difference.

## Install

Use Python 3.10+ from the directory containing `checker.py`. The only direct runtime dependency is scikit-learn. No API keys, network calls at runtime, or model downloads are needed.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell instead
# .\.venv\Scripts\Activate.ps1

python -m pip install scikit-learn==1.7.2
```

## Run

```bash
python checker.py --source source.txt --answer answer.txt
python checker.py --source source.txt --answer answer.txt --json
```

Both inputs are UTF-8 text files. Newlines separate claims, so keep each sentence on one line. Multiple sentences on a line also work. Successful checks exit with code 0 regardless of the verdict. Invalid arguments, unreadable files, and empty inputs produce an error on stderr and exit with code 2.

The included examples share one fictional source. Run them from the project root.

```bash
python checker.py --source examples/source.txt --answer examples/supported.txt
python checker.py --source examples/source.txt --answer examples/hallucinated.txt
python checker.py --source examples/source.txt --answer examples/changed-number.txt
python checker.py --source examples/source.txt --answer examples/negated.txt
python checker.py --source examples/source.txt --answer examples/negated.txt --json
```

| Answer | Supported | Uncertain | Unsupported | Groundedness |
| --- | ---: | ---: | ---: | ---: |
| supported | 3 | 0 | 0 | 100% |
| hallucinated | 1 | 1 | 3 | 20% |
| changed-number | 0 | 0 | 2 | 0% |
| negated | 0 | 0 | 1 | 0% |

## Sample output

From the changed-number example, with both claims shown in answer order.

```text
Groundedness: 0% (0/2 supported)

Verdict       Count    Share
------------  -----  -------
supported         0     0.0%
uncertain         0     0.0%
unsupported       2   100.0%

[1] supported -> unsupported | cosine 0.8593
  Claim: The ferry carries 180 passengers on each trip across the harbour.
  Evidence [S2]: "The ferry carries 120 passengers on each trip across the harbour."
  Reason: Number mismatch: 180 vs 120 in evidence.

[2] supported -> unsupported | cosine 0.8400
  Claim: Solar panels supply 85% of the ferry's daily energy.
  Evidence [S4]: "Solar panels supply 65% of the ferry's daily energy."
  Reason: Number mismatch: 85% vs 65% in evidence.
```

Use `--json` to emit a single JSON object to stdout. It contains `groundedness_pct`, `counts`, and an ordered `claims` array. Each entry includes `claim`, one-based `source_id`, `evidence`, the full-precision `score`, `base_verdict`, final `verdict`, and `reasons`. See [run-output.txt](run-output.txt) for all four text reports, a JSON example, and the test run.

## Approach

1. **Split sentences.** Keep the original text for citations. Split at line breaks or terminal punctuation, with exceptions for decimals, common titles, and abbreviations.
2. **Rank the evidence.** Normalize common date and number formats for matching. Build a shared word vocabulary, then fit smoothed TF-IDF weights on source sentences alone. This penalizes new answer words and keeps each score independent of other claims. Compare each claim with every source sentence using cosine similarity. The earliest sentence wins a tie. An all-zero tie is explicitly labeled as no overlap.
3. **Apply the thresholds.** Use the full score before rounding for display.

| Cosine score | Baseline verdict |
| --- | --- |
| 0.55 or higher | supported |
| 0.30 up to but excluding 0.55 | uncertain |
| Below 0.30 | unsupported |

4. **Check the best quote.** Compare calendar dates, quantities, likely proper names, and negative cues. A replacement value or a negation on just one side forces unsupported. An extra detail without a corresponding value in the source, or the same values in a different order, caps the verdict at uncertain. Checks only lower confidence. A shorter claim can omit source details.
5. **Summarize.** Groundedness is `100 × supported claims / all claims`, rounded to two decimal places. Each sentence gets one vote. Uncertain claims earn no partial credit.

## Tests

pytest is a development dependency. Tested with Python 3.13.5, scikit-learn 1.7.2 and pytest 8.4.2.

```bash
python -m pip install pytest==8.4.2
python -m pytest -q
```

The suite covers score boundaries, verbatim citations, tie handling, normalized dates and amounts, role reversals, negation in either direction, combined conflicts, empty files, UTF-8 input, and the four example reports.

## Limitations

- A high similarity measures shared vocabulary. A paraphrase can score poorly, and a changed verb can pass. Unsupported means the selected evidence is insufficient or appears contradictory. The tool cannot verify the source itself.
- Only one source sentence is checked per claim. A sentence containing several facts can need several quotes. Pronouns and conflicting source passages are unresolved.
- Capitalization is a rough proxy for names. It can flag sentence-initial common nouns and miss lowercase names or aliases. Negation checks do not resolve scope or double negatives.
- Dates and amounts use English-oriented patterns. Four-digit values from 1900 to 2099 can be mistaken for years. Ambiguous numeric dates, written-out numbers, unit conversions, and unusual abbreviations need review.

## What I’d improve

I’d label a small set of paraphrases, contradictions, and partial matches, then measure evidence retrieval accuracy separately from verdict precision and recall. I’d use those errors to tune the thresholds, compare multiple source sentences, and associate quantities with the specific people or objects they describe.
