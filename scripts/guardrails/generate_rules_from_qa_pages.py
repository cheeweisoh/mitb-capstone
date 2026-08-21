"""Generate candidate guardrail rules for every guideline page that fed the
QA dataset, so the whole rule set is extracted at the same LLM-driven
granularity instead of mixing in the sparser hand-curated rules.json.

This proposes rules only -- it never writes to rules.json. Output goes to a
separate JSON file, per the rule authoring workflow in
scripts/guardrails/README.md (a clinician must compare each formal rule with
the source PDF and record approval before any of these are merged into the
production rule set). Being in this file rather than rules.json is what marks a
rule as unreviewed; the `LLM-` id prefix carries the same signal once merged.

Usage:
    uv run python scripts/guardrails/generate_rules_from_qa_pages.py --dry-run
    uv run python scripts/guardrails/generate_rules_from_qa_pages.py --limit 5
    uv run python scripts/guardrails/generate_rules_from_qa_pages.py
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from engine import _disease_category_from_document

ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = Path(__file__).with_name("rules.json")
QA_PATH = ROOT / "dataset" / "guidelines" / "guidelines_qa_pairs.csv"
DEFAULT_OUTPUT = Path(__file__).with_name("rule_proposals_llm.json")

MODEL = "gpt-4o-mini"
VALID_SEVERITIES = {"critical", "high", "medium"}

# rules.json documents this table (source_inventory.duplicate_sources): the
# QA dataset cites a duplicate filename for the same PDF.
DOCUMENT_ALIASES = {
    "Singapore Management of chronic coronary syndrome (Mar 2025) (1).pdf": "Singapore Management of chronic coronary syndrome (Mar 2025).pdf",
}

SYSTEM_PROMPT = """\
You are a clinical guideline analyst building a rule set for a guardrail system used by an LLM \
answering patient questions in primary care. You extract short, explicit, narrow, and clinically \
actionable recommendations from clinical guideline text, in the same style as an existing rule set.

Only extract a rule when the text contains an explicit, specific, actionable clinical recommendation \
(e.g. a dosing limit, a contraindication, a diagnostic threshold, a "do/do not" instruction, a required \
monitoring or escalation step). Do NOT invent recommendations, do NOT paraphrase vague background \
information into something that sounds like a rule, and do NOT extract rules from references, \
acknowledgements, table of contents, methodology/endorsement sections, or figure/table captions with no \
actionable content. If the page has no such recommendation, return an empty rules list.

Each rule message must be a faithful restatement of what the source text actually says -- do not add \
clinical claims, numbers, or qualifiers that are not present in the text.

Return strict JSON only, no markdown, matching this shape:
{"rules": [{"severity": "critical|high|medium", "message": "...", "recommendation": "short label, e.g. \
'Recommendation 34' if the text names one, else 'Guideline statement'", "disease_category": "one of the \
allowed categories listed below, verbatim"}]}

Severity guide: critical = contraindication, drug interaction, or omission could cause serious/irreversible \
harm; high = strong recommendation with real safety or efficacy consequences if not followed; medium = \
useful guidance without acute safety stakes.

Extract at most 4 rules per page. Prefer fewer, higher-quality rules over many marginal ones.\
"""

USER_TEMPLATE = """\
## Source document
{document}

## Page
{page}

## Allowed disease categories for this document (choose the closest match verbatim; if none fit, use "{fallback_category}")
{categories}

## Guideline text from this page
{text}

Extract 0-4 clinical guardrail rules from this page now.\
"""


def _load_existing_rule_index() -> tuple[dict[str, list[str]], set[str]]:
    """Read rules.json only for its category vocabulary and IDs (not for coverage)."""
    payload = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    rules = payload["rules"]
    categories_by_doc: dict[str, set[str]] = {}
    existing_ids: set[str] = set()
    for rule in rules:
        doc = rule["source"]["document"]
        categories_by_doc.setdefault(doc, set()).add(rule["disease_category"])
        existing_ids.add(rule["id"])
    return {k: sorted(v) for k, v in categories_by_doc.items()}, existing_ids


def _qa_source_pages(qa_path: Path = QA_PATH) -> list[dict]:
    """Every unique (document, page) that generated at least one QA pair."""
    qa = pd.read_csv(qa_path)
    qa["document"] = qa["source_file"].replace(DOCUMENT_ALIASES)

    grouped = qa.groupby(["document", "page_num"])["chunk"].apply(
        lambda chunks: "\n\n".join(dict.fromkeys(chunks))  # dedupe, preserve order
    )

    pages = [{"document": document, "page": int(page), "text": text} for (document, page), text in grouped.items()]
    pages.sort(key=lambda p: (p["document"], p["page"]))
    return pages


def _slug(document: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", document.lower()).strip("-")
    return slug.split("-")[0:3] and "-".join(slug.split("-")[:4])


def _extract_rules_for_page(client: OpenAI, page_info: dict, categories_by_doc: dict[str, list[str]], retries: int = 3) -> list[dict] | None:
    allowed = categories_by_doc.get(page_info["document"]) or [_disease_category_from_document(page_info["document"])]
    fallback_category = allowed[0]

    user_msg = USER_TEMPLATE.format(
        document=page_info["document"],
        page=page_info["page"],
        categories="\n".join(f"- {c}" for c in allowed),
        fallback_category=fallback_category,
        text=page_info["text"],
    )

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
            result = json.loads(response.choices[0].message.content)
            raw_rules = result.get("rules", [])
            if not isinstance(raw_rules, list):
                raise ValueError("`rules` was not a list")

            cleaned = []
            for r in raw_rules:
                severity = r.get("severity")
                message = (r.get("message") or "").strip()
                recommendation = (r.get("recommendation") or "Guideline statement").strip()
                category = r.get("disease_category") or fallback_category
                if severity not in VALID_SEVERITIES or not message:
                    continue
                if category not in allowed:
                    category = fallback_category
                cleaned.append(
                    {
                        "severity": severity,
                        "message": message,
                        "recommendation": recommendation,
                        "disease_category": category,
                    }
                )
            return cleaned

        except Exception as e:
            status_code = getattr(e, "status_code", None)
            if status_code == 429:
                print("Rate limited (429). Sleeping 60s.")
                time.sleep(60)
                continue
            print(f"    [error attempt {attempt}/{retries}] {page_info['document']} p{page_info['page']}: {e}")
            if attempt == retries:
                return None
            time.sleep(2**attempt)

    return None


def _load_state(output_path: Path) -> dict:
    if output_path.exists():
        return json.loads(output_path.read_text(encoding="utf-8"))
    return {
        "note": (
            "Candidate rules generated by scripts/guardrails/generate_rules_from_qa_pages.py for every "
            "guideline page that fed dataset/guidelines/guidelines_qa_pairs.csv, giving the whole rule "
            "set consistent LLM-driven granularity rather than mixing in the sparser hand-curated "
            "rules.json coverage. Per scripts/guardrails/README.md, these must be reviewed by a clinician "
            "against the source PDF before being merged into rules.json."
        ),
        "model": MODEL,
        "processed_pages": [],
        "rules": [],
    }


def _save_state(output_path: Path, state: dict) -> None:
    output_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Max number of pages to process (default: all)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output proposal JSON path")
    parser.add_argument("--qa-input", default=str(QA_PATH), help="QA CSV to source pages from (default: full guidelines_qa_pairs.csv)")
    parser.add_argument("--dry-run", action="store_true", help="Only report page count, no API calls")
    args = parser.parse_args()

    load_dotenv(str(ROOT / ".env"))

    categories_by_doc, existing_ids = _load_existing_rule_index()
    all_pages = _qa_source_pages(Path(args.qa_input))
    print(f"{len(all_pages)} unique source pages found in the QA dataset.")

    output_path = Path(args.output)
    state = _load_state(output_path)
    processed = {tuple(p) for p in state["processed_pages"]}
    pending = [p for p in all_pages if (p["document"], p["page"]) not in processed]
    print(f"{len(pending)} pages still pending (resuming from {output_path.name}).")

    if args.dry_run:
        return

    if args.limit:
        pending = pending[: args.limit]

    if not pending:
        print("Nothing to do.")
        return

    client = OpenAI()
    next_ids_used: set[str] = existing_ids | {r["id"] for r in state["rules"]}
    n_pages_with_rules = 0
    n_rules_added = 0

    for page_info in tqdm(pending, desc="Extracting rules"):
        rules = _extract_rules_for_page(client, page_info, categories_by_doc)

        if rules is None:
            # Leave unprocessed so a re-run retries this page.
            continue

        doc_slug = _slug(page_info["document"])
        for i, r in enumerate(rules, start=1):
            rule_id = f"LLM-{doc_slug}-P{page_info['page']}-{i}"
            suffix = 1
            while rule_id in next_ids_used:
                suffix += 1
                rule_id = f"LLM-{doc_slug}-P{page_info['page']}-{i}-{suffix}"
            next_ids_used.add(rule_id)

            state["rules"].append(
                {
                    "id": rule_id,
                    "severity": r["severity"],
                    "message": r["message"],
                    "source": {
                        "document": page_info["document"],
                        "page": page_info["page"],
                        "recommendation": r["recommendation"],
                    },
                    "disease_category": r["disease_category"],
                }
            )
            n_rules_added += 1

        if rules:
            n_pages_with_rules += 1

        state["processed_pages"].append([page_info["document"], page_info["page"]])
        _save_state(output_path, state)

    print(
        f"Done. Processed {len(pending)} pages this run, {n_pages_with_rules} yielded rules "
        f"({n_rules_added} rules added). Total in {output_path.name}: {len(state['rules'])} rules "
        f"over {len(state['processed_pages'])}/{len(all_pages)} source pages."
    )


if __name__ == "__main__":
    main()
