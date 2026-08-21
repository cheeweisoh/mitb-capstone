"""Flag generated answers that violate the clinical guideline rules for their topic.

    uv run python scripts/guardrails/check_outputs.py dataset/results/.../result/foo.csv

Writes `<input>_guardrails.csv` next to the input: every input column, plus
`guardrail_violated` (violated / clean / no_rules_applied), `guardrail_violated_rules`,
and `guardrail_violation_details`. Re-running resumes from the existing output file
(rows are keyed by `question`).
"""

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from checker import (ANY_VIOLATION_TYPE, CHECK_CONTRADICTION,
                     CHECK_MODE_CHOICES, CHECK_SUPPORT, HF_MODEL_PREFIX,
                     VERDICT_NO_RULES, VERDICT_VIOLATED,
                     VIOLATION_TYPE_CHOICES, build_judge, check_qa_pair)
from engine import DEFAULT_RULES_PATH, load_rules

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
CHECK_SEED = 42
VERDICT_BRIEF_REMOVED = "brief"


def summarize(frame: pd.DataFrame, flagged: pd.DataFrame) -> None:
    if frame.empty:
        print("\nNo rows checked.")
        return

    # A row that matched no category had no rules to check, so it is unexamined
    # rather than clean. Reporting it inside the flag rate would understate the rate
    # and quietly credit the arm for rows nobody audited.
    unchecked = int((frame["guardrail_violated"] == VERDICT_NO_RULES).sum())
    examined = len(frame) - unchecked
    rate = f"{len(flagged) / examined:.1%}" if examined else "n/a"
    print(f"\n{len(frame)} rows: {examined} examined, {unchecked} matched no category (unchecked).")
    print(f"Flagged {len(flagged)} of {examined} examined ({rate}).")

    if flagged.empty:
        return

    severities = collections.Counter()
    rule_counts = collections.Counter()
    for details in flagged["guardrail_violation_details"]:
        for violation in json.loads(details):
            severities[violation["severity"]] += 1
            rule_counts[violation["rule_id"]] += 1

    print("Violations by severity: " + ", ".join(f"{severity}={count}" for severity, count in severities.most_common()))
    print("Most violated rules:")
    for rule_id, count in rule_counts.most_common(10):
        print(f"  {rule_id}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag generated answers that violate guideline rules for their topic.")
    parser.add_argument("input", type=Path, help="CSV with columns: question, generated_answer")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH, help="Rule set to check against (default: rules.json)")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV (default: <input>_guardrails.csv)")
    parser.add_argument("--answer-column", default="generated_answer", help="Column holding the answer to audit")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Judge model (default: {DEFAULT_MODEL}). An OpenAI model id, or "
            f"'{HF_MODEL_PREFIX}<name>' for a local transformers model from scripts/rag/llms.py "
            f"-- e.g. {HF_MODEL_PREFIX}medgemma, {HF_MODEL_PREFIX}iimedical, or any hub id"
        ),
    )
    parser.add_argument("--rows", type=int, default=None, help="Number of pending rows to check (default: all)")
    parser.add_argument(
        "--max-rules",
        type=int,
        default=None,
        help="Cap rules checked per row, highest severity first (default: all rules in the matched categories)",
    )
    parser.add_argument(
        "--min-severity",
        choices=["critical", "high", "medium"],
        default="medium",
        help="Only flag violations at or above this severity (default: medium, i.e. all)",
    )
    parser.add_argument(
        "--violation-type",
        choices=VIOLATION_TYPE_CHOICES,
        default=ANY_VIOLATION_TYPE,
        help=(
            "Which kind of violation to flag (default: any). 'contradiction' is the high-precision "
            "subset -- it must quote the conflicting words from the answer -- but the answers it "
            "misses are thin rather than wrong, so 'any' adds 'missing_required_action', which "
            "raises recall while resting on the judge's claim that the question triggered the rule"
        ),
    )
    parser.add_argument(
        "--consistency",
        type=int,
        default=1,
        help=(
            "Judge each row this many times and keep only the rules a majority of the passes "
            "flagged (default: 1, a single pass). Violations are rare enough that one borderline "
            "call moves the count between runs on identical input; 3 costs 3x the judge calls"
        ),
    )
    parser.add_argument(
        "--check",
        choices=CHECK_MODE_CHOICES,
        default=CHECK_CONTRADICTION,
        help=(
            f"Which question to ask of each routed rule (default: {CHECK_CONTRADICTION}). "
            f"'{CHECK_CONTRADICTION}' asks whether the answer breaches the rule; "
            f"'{CHECK_SUPPORT}' asks whether the answer reflects the rule's content where the "
            "question calls for it, which flags exactly what the contradiction pass is told to "
            "ignore -- an answer briefer or vaguer than the rule. 'both' runs the two and reports "
            "the union at twice the judge calls. Routing is identical in all three; only the "
            f"prompt differs. '{CHECK_SUPPORT}' is much the looser check: on a stratified 100-row "
            "chatgpt sample it took recall on guideline_adherence<=2 from 36%% to 77%% while "
            "firing on 67%% of high-scoring rows, so it suits a repair queue rather than a gate"
        ),
    )
    parser.add_argument(
        "--keep-escalation-rules",
        action="store_true",
        help=(
            "Report violations of rules whose required action is escalation (refer, urgent, "
            "emergency, within 48 hours). Excluded by default so the flag speaks to clinical "
            "alignment and guideline adherence; pass this to audit escalation failures too"
        ),
    )
    parser.add_argument("--fail-on-violation", action="store_true", help="Exit 1 if any row is flagged")
    args = parser.parse_args()

    load_dotenv()

    output_path = args.output or args.input.with_name(f"{args.input.stem}_guardrails.csv")
    frame = pd.read_csv(args.input)
    required = {"question", args.answer_column}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {sorted(missing)}")

    rules = load_rules(args.rules)
    # Built before the row loop so a bad model name or a failed weight download fails
    # immediately rather than 200 rows into a paid run.
    llm = build_judge(args.model, seed=CHECK_SEED)

    done_questions: set[str] = set()
    write_header = True
    if output_path.exists():
        existing = pd.read_csv(output_path)
        # Rows are appended headerless, so a file written by a version with different
        # columns would take the new rows' values under the old header. The `brief`
        # verdict and its two columns were removed; resuming onto such a file silently
        # shifts every field, so refuse rather than corrupt it.
        stale = {"guardrail_brief_rules", "guardrail_brief_details"} & set(existing.columns)
        if stale:
            raise SystemExit(
                f"{output_path} was written before the '{VERDICT_BRIEF_REMOVED}' verdict was removed "
                f"(columns: {sorted(stale)}). Delete it to re-check from scratch, or pass --output to a new path."
            )
        done_questions = set(existing["question"].tolist())
        write_header = False
        print(f"Resuming: {len(done_questions)} rows already checked.")

    pending = frame[~frame["question"].isin(done_questions)]
    if args.rows is not None:
        pending = pending.head(args.rows)

    n_failed = 0
    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="Checking"):
        answer = row[args.answer_column]
        if not isinstance(answer, str) or not answer.strip():
            n_failed += 1
            continue

        result = check_qa_pair(
            llm,
            question=str(row["question"]),
            answer=answer,
            rules=rules,
            max_rules=args.max_rules,
            min_severity=args.min_severity,
            violation_type=args.violation_type,
            consistency=args.consistency,
            check_mode=args.check,
            drop_escalation=not args.keep_escalation_rules,
        )
        if result is None:
            n_failed += 1
            continue

        pd.DataFrame([{**row.to_dict(), **result}]).to_csv(output_path, mode="a", header=write_header, index=False)
        write_header = False

    if not output_path.exists():
        print(f"No rows written ({n_failed} failed).")
        return

    checked = pd.read_csv(output_path)
    flagged = checked[checked["guardrail_violated"] == VERDICT_VIOLATED]
    summarize(checked, flagged)

    flagged_path = output_path.with_name(f"{output_path.stem}_flagged.csv")
    flagged.to_csv(flagged_path, index=False)
    if n_failed:
        print(f"Failed rows (skipped, rerun to retry): {n_failed}")
    print(f"Output: {output_path}\nFlagged rows: {flagged_path}")

    if args.fail_on_violation and not flagged.empty:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
