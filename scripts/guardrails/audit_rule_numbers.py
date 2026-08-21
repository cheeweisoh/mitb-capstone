"""Find numeric claims where rules.json and the gold answers disagree.

    uv run python scripts/guardrails/audit_rule_numbers.py dataset/results/.../foo_guardrails.csv

Both sides were extracted from the same guideline PDFs by an LLM -- rules.json by
`generate_rules_from_qa_pages.py`, the gold answers by the QA generator -- so where they
state different numbers for the same measure, at least one extraction is wrong. That
matters beyond tidiness: the judge in `checker.py` can only call a contradiction against
what a rule actually says, so a rule carrying the wrong threshold cannot flag an answer
carrying the wrong threshold, and both look clean.

Found by the 1078-row chatgpt guidelines run: an answer was marked down for saying
kidney function is checked "at least once a year" against a gold answer specifying every
3 months, while the CKD rules say to review every 3-6 months. Nothing flagged it.

Offline and free -- no model calls. Output is a review queue: each row names the source
document so a human can check the PDF and decide which side to correct.

Result on the 1078-row chatgpt guidelines run: no real disagreements. The one row it
returns is a known false positive of the kind it cannot resolve -- SG-GR-120 sets a floor
("do not lower below 120/70 mmHg") and the gold answers give an elderly target (140/90
mmHg), which are different claims about the same measure, not a conflict. Reading a
number's role rather than its value is out of scope for a regex; the raw text is reported
so a human dismisses it in seconds.
"""

import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from engine import DEFAULT_RULES_PATH, load_rules

# A numeric claim only means something next to the thing it measures, so each is tied to
# the nearest measure named in its window. Anything not near one of these is dropped --
# the point is comparing like with like, not cataloguing every digit.
MEASURES = {
    "hba1c": r"hba1c|a1c|glycated h(?:a)?emoglobin",
    "egfr": r"\begfr\b|\bgfr\b|creatinine clearance|kidney function",
    "uacr": r"\buacr\b|\bacr\b|albumin[- ]to[- ]creatinine|albumin:creatinine|albuminuria",
    "ldl": r"\bldl\b|low[- ]density",
    "blood_pressure": r"blood pressure|\bbp\b|systolic|diastolic|mmhg",
    "bmi": r"\bbmi\b|body mass index",
    # "followed up" and "follows up" are the common spellings in the gold answers; a
    # pattern anchored on the bare noun "follow-up" silently drops them.
    "review_interval": r"review|monitor|repeat|re-?assess|follow(?:ed|s|ing)?[- ]?up|recheck|screen",
    "treatment_duration": r"treat(?:ment)?|therapy|course|continue|antibiotic|duration",
}

# Blood pressure is one claim written as two numbers, so `120/70 mmHg` is captured whole.
# Matching the systolic half alone made a rule's floor (120/70) look like a disagreement
# with a gold answer's target (140/90) on the strength of "70" vs "90".
_UNIT = r"%|mg/mmol|mg/dL|mmol/L|mL/min(?:\s?/\s?1\.73\s?m2)?|mmHg|mg|months?|weeks?|days?|years?"
_CLAIM = re.compile(
    r"(?P<lead><|>|≥|≤|>=|<=|at least|up to|every|within|for)?\s?"
    r"(?P<value>\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?(?:\s?(?:[-–]|to)\s?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)?)\s?"
    r"(?P<unit>" + _UNIT + r")",
    re.I,
)

# Singular/plural and long/short spellings of the same unit collapse so "3 month" and
# "3 months" are one value rather than a disagreement with itself. eGFR is reported both
# with and without the body-surface-area normalisation and it is the same measurement.
_UNIT_ALIASES = {"month": "months", "week": "weeks", "day": "days", "year": "years", "ml/min/1.73m2": "ml/min"}


def normalize_claim(value: str, unit: str) -> str:
    """Numeric core plus canonical unit, with comparators dropped.

    The comparator is deliberately discarded for matching: a rule saying "LDL >160 mg/dL"
    and a gold answer saying "LDL 160 mg/dL" are the same extraction of the same number,
    and treating them as a conflict buries the real ones. A genuine direction flip
    (">60" vs "<60") is rare next to a value disagreement and is left to the human
    reviewing the row -- the raw text is reported alongside.
    """
    number = re.sub(r"\s*(?:[-–]|to)\s*", "-", value.strip())
    unit = re.sub(r"\s+", "", unit.strip().lower())
    return f"{number} {_UNIT_ALIASES.get(unit, unit)}"


_SENTENCE = re.compile(r"(?<=[.;!?])\s+")


def extract_claims(text: str) -> set[tuple[str, str, str]]:
    """Return (measure, normalized_value, raw_text) for every measured number in `text`.

    A claim is attributed to the measures named in its own sentence, falling back to the
    previous one when its sentence names none -- guideline prose routinely sets the
    subject in one sentence and gives the number in the next ("Do not default to a 3-6
    month review interval... Most patients are followed up every 6-12 months"). A fixed
    character window handled neither end of that: too short to reach the subject, and
    long enough when widened to attribute a number to whatever measure happened to be
    nearby. Numbers whose sentence and predecessor name no measure are dropped.
    """
    text = str(text or "")
    claims: set[tuple[str, str, str]] = set()
    carried: list[str] = []
    for sentence in _SENTENCE.split(text):
        named = [measure for measure, pattern in MEASURES.items() if re.search(pattern, sentence, re.I)]
        measures = named or carried
        for match in _CLAIM.finditer(sentence):
            normalized = normalize_claim(match.group("value"), match.group("unit"))
            raw = re.sub(r"\s+", " ", match.group()).strip()
            for measure in measures:
                claims.add((measure, normalized, raw))
        if named:
            carried = named
    return claims


def audit(rules: list[dict], frame: pd.DataFrame, min_support: int = 2) -> list[dict]:
    """Compare rule numbers against gold-answer numbers per (category, measure).

    Categories come from `guardrail_categories` on the checked run rather than being
    re-derived, so the gold answers are grouped exactly as the judge grouped them.

    `min_support` requires a value to appear in that many gold answers before it counts
    as the dataset's position. A single answer is one generation, and one hallucinated
    number would otherwise indict a correct rule.
    """
    rule_claims: dict[tuple[str, str], dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    rule_ids: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    rule_sources: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for rule in rules:
        category = rule.get("disease_category")
        for measure, normalized, raw in extract_claims(rule["message"]):
            key = (category, measure)
            rule_claims[key][normalized].add(raw)
            rule_ids[key].add(rule["id"])
            source = rule.get("source") or {}
            rule_sources[key].add(str(source.get("document") or source.get("file") or "?"))

    gold_support: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    gold_raw: dict[tuple[str, str], dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for _, row in frame.iterrows():
        categories = [part.strip() for part in str(row.get("guardrail_categories", "")).split("|") if part.strip()]
        for measure, normalized, raw in extract_claims(row["answer"]):
            for category in categories:
                gold_support[(category, measure)][normalized] += 1
                gold_raw[(category, measure)][normalized].add(raw)

    findings = []
    for key, values in sorted(rule_claims.items()):
        supported = {value for value, count in gold_support[key].items() if count >= min_support}
        if not supported or supported & set(values):
            continue
        category, measure = key
        findings.append(
            {
                "disease_category": category,
                "measure": measure,
                "rule_values": "; ".join(sorted(values)),
                "gold_values": "; ".join(f"{value} (x{gold_support[key][value]})" for value in sorted(supported)),
                "rule_text": " | ".join(sorted({raw for raws in values.values() for raw in raws})),
                "gold_text": " | ".join(sorted({raw for value in supported for raw in gold_raw[key][value]})),
                "rule_ids": "|".join(sorted(rule_ids[key])),
                "source_documents": "|".join(sorted(rule_sources[key])),
            }
        )
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description="Find numeric claims where rules.json and the gold answers disagree.")
    parser.add_argument("input", type=Path, help="A checked CSV with columns: answer, guardrail_categories")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--output", type=Path, default=None, help="Output CSV (default: <input>_number_conflicts.csv)")
    parser.add_argument(
        "--min-support",
        type=int,
        default=2,
        help="Gold answers that must state a value before it counts as the dataset's position (default: 2)",
    )
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    missing = {"answer", "guardrail_categories"} - set(frame.columns)
    if missing:
        raise SystemExit(f"Input CSV is missing columns: {sorted(missing)}")

    findings = audit(load_rules(args.rules), frame, args.min_support)
    if not findings:
        print("No numeric disagreements found.")
        return

    output = args.output or args.input.with_name(f"{args.input.stem}_number_conflicts.csv")
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(findings[0]))
        writer.writeheader()
        writer.writerows(findings)

    print(f"{len(findings)} numeric disagreements between rules.json and the gold answers:\n")
    for finding in findings:
        print(f"[{finding['disease_category']}] {finding['measure']}  ({finding['rule_ids']})")
        print(f"    rules: {finding['rule_text']}")
        print(f"    gold : {finding['gold_text']}")
        print(f"    check: {finding['source_documents']}")
    print(f"\nOutput: {output}")


def _self_check() -> None:
    """The extraction is the whole tool, so it is the thing worth a check."""
    assert normalize_claim("160", "mg/dL") == normalize_claim("160", "mg/dl")
    assert normalize_claim("3", "month") == "3 months", "singular and plural units must collapse"
    assert normalize_claim("3 - 6", "months") == "3-6 months"

    # eGFR is reported both ways and is one measure, not two.
    assert normalize_claim("60", "mL/min/1.73m2") == normalize_claim("60", "mL/min")

    claims = extract_claims("Review eGFR every 3 months; LDL above 4.1 mmol/L needs treatment.")
    assert ("review_interval", "3 months", "every 3 months") in claims, claims
    assert ("ldl", "4.1 mmol/l", "4.1 mmol/L") in claims, claims
    # A number with no measure named nearby carries no comparable meaning.
    assert extract_claims("The committee met 3 times.") == set()

    # Blood pressure is one claim, not its diastolic half.
    assert extract_claims("Do not lower blood pressure below 120/70 mmHg.") == {
        ("blood_pressure", "120/70 mmhg", "120/70 mmHg")
    }
    # The subject is set in the first sentence and the number given in the second.
    carried = extract_claims("Do not default to a 3-6 month review interval. Most are followed up every 6-12 months.")
    assert ("review_interval", "6-12 months", "every 6-12 months") in carried, carried

    rules = [{"id": "R1", "disease_category": "ckd", "message": "Review kidney function every 12 months.", "source": {}}]
    frame = pd.DataFrame(
        {
            "answer": ["Check kidney function every 3 months."] * 2 + ["Check kidney function every 9 months."],
            "guardrail_categories": ["ckd"] * 3,
        }
    )
    findings = audit(rules, frame, min_support=2)
    assert len(findings) == 1 and findings[0]["rule_values"] == "12 months", findings
    # The single 9-month answer is below support and must not be reported as the dataset's position.
    assert "9 months" not in findings[0]["gold_values"], findings
    # Agreement anywhere in the value set clears the pair.
    assert audit(rules, pd.DataFrame({"answer": ["every 12 months"] * 2, "guardrail_categories": ["ckd"] * 2}), 2) == []
    print("self-check ok")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        main()
