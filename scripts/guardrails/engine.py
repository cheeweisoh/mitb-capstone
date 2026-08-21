import json
import re
from functools import cache
from pathlib import Path
from typing import Any

DEFAULT_RULES_PATH = Path(__file__).with_name("rules.json")
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2}
# Same local encoder build_evidence_pool.py uses, so rule ranking costs no API
# calls and stays comparable with how the evaluator's pool was assembled.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CATEGORY_BY_DOCUMENT = {
    "asthma-management": "asthma",
    "atopic dermatitis": "atopic dermatitis",
    "supplementary guide for ad": "atopic dermatitis",
    "supplement on additional treatment options": "osteoporosis",
    "initiating-basal-insulin": "basal insulin in type 2 diabetes",
    "chronic coronary syndrome": "chronic coronary syndrome",
    "chronic obstructive pulmonary disease": "copd",
    "ckd": "chronic kidney disease",
    "dengue": "dengue",
    "foot-assessment": "diabetic foot assessment",
    "generalised anxiety disorder": "generalised anxiety disorder",
    "gdm": "gestational diabetes",
    "gout": "gout",
    "headache": "headache imaging",
    "hypertension": "hypertension",
    "knee osteoarthritis": "knee osteoarthritis",
    "lipid management": "lipid management",
    "low-back-pain": "low back pain imaging",
    "major depressive disorder": "major depressive disorder",
    "managing-pre-diabetes": "pre-diabetes",
    "oral-anticoagulation": "atrial fibrillation anticoagulation",
    "osteoporosis": "osteoporosis",
    "stroke rehabilitation": "stroke rehabilitation",
    "t2dm-personalising-medications": "type 2 diabetes medications",
    "uti-appropriate-diagnosis": "urinary tract infection",
    "vte": "venous thromboembolism",
    "chest-x-ray": "chest x-ray ordering",
}
# Abbreviations and lay terms the classifier reaches for, rewritten into the vocabulary's
# own wording before matching. Every value must be an exact category name, so an
# approximate value silently resolves to nothing; the invariant is asserted in
# tests/test_guardrail_checker.py.
CATEGORY_ALIASES = {
    "ckd": "chronic kidney disease",
    "chronic obstructive pulmonary disease": "copd",
    "eczema": "atopic dermatitis",
    "t2dm": "type 2 diabetes medications",
    "type 2 diabetes": "type 2 diabetes medications",
    "type 2 diabetes mellitus": "type 2 diabetes medications",
    "af": "atrial fibrillation anticoagulation",
    "afib": "atrial fibrillation anticoagulation",
    "atrial fibrillation": "atrial fibrillation anticoagulation",
    "vte": "venous thromboembolism",
    "dvt": "venous thromboembolism",
    "pulmonary embolism": "venous thromboembolism",
    "uti": "urinary tract infection",
    "gdm": "gestational diabetes",
    "gad": "generalised anxiety disorder",
    "generalized anxiety disorder": "generalised anxiety disorder",
    "mdd": "major depressive disorder",
    "depression": "major depressive disorder",
    "oa": "knee osteoarthritis",
    "osteoarthritis": "knee osteoarthritis",
    "stroke": "stroke rehabilitation",
    "high blood pressure": "hypertension",
    "cholesterol": "lipid management",
    "prediabetes": "pre-diabetes",
}


def _disease_category_from_document(document: str) -> str:
    document = document.casefold()
    for needle, category in CATEGORY_BY_DOCUMENT.items():
        if needle in document:
            return category
    return Path(document).stem


def load_rules(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate rules from a JSON rule set."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    rules = payload.get("rules")
    if not isinstance(rules, list):
        raise ValueError("Rule file must contain a 'rules' list.")

    seen: set[str] = set()
    for rule in rules:
        rule_id = rule.get("id")
        if not rule_id or rule_id in seen:
            raise ValueError(f"Rule IDs must be present and unique: {rule_id!r}")
        seen.add(rule_id)
    return rules


def disease_category(rule: dict[str, Any]) -> str:
    """Return the disease category inferred from the rule source document."""
    return str(rule.get("disease_category") or _disease_category_from_document(str(rule.get("source", {}).get("document", ""))))


def guardrail_categories(rules: list[dict[str, Any]] | None = None) -> list[str]:
    """Return known disease categories for LLM classification."""
    return sorted({disease_category(rule) for rule in (rules or _default_rules())})


def guardrail_category_prompt(question: str, answer: str, rules: list[dict[str, Any]] | None = None) -> str:
    """Build a constrained classification prompt for selecting guardrail categories.

    The QA pair is classified together rather than the question alone: an answer often
    names the condition or drug class that the question only alludes to, so the pair
    selects rules the question by itself would miss.
    """
    categories = "\n".join(f"- {category}" for category in guardrail_categories(rules))
    return (
        "Classify the patient question and the answer given to it into up to three disease "
        "categories for guideline guardrails.\n"
        "Return only category names from the list, separated by commas, or none if no category applies.\n\n"
        f"Categories:\n{categories}\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        "Categories:"
    )


def normalize_guardrail_categories(category: str | list[str] | tuple[str, ...] | None, rules: list[dict[str, Any]] | None = None) -> list[str]:
    """Map a model response to the known categories it names, capped at three.

    Categories used to be sub-split by topic within a condition ("osteoporosis -
    diagnosis and risk assessment", "... - medication choice and monitoring"), which a
    classifier reading a patient question had no way to resolve and no reason to, so
    matching ran on the condition alone and expanded back to every sub-split of it. The
    rule files now tag one category per condition, so a category name is the match key
    and the expansion is gone. Aliases are still needed: a reply of "CKD" or "eczema"
    names no category verbatim, and before they were handled such replies normalised to
    nothing and the row was recorded as `no_rules_applied` having never been audited --
    180 of 1078 rows on the augmented run.
    """
    if not category:
        return []
    if isinstance(category, (list, tuple)):
        matched: list[str] = []
        for item in category:
            for normalized in normalize_guardrail_categories(item, rules):
                if normalized not in matched:
                    matched.append(normalized)
        return matched

    cleaned = category.casefold().strip()
    if re.sub(r"[^a-z0-9]+", "", cleaned) in {"", "none", "na", "notapplicable", "nocategory"}:
        return []

    # The classifier is told to answer with category names, and mostly does, but it also
    # reaches for the abbreviation or the lay term. Rewriting those into the vocabulary's
    # own wording lets one matcher handle both.
    for alias, canonical in CATEGORY_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", cleaned):
            cleaned = f"{cleaned} | {canonical}"

    # Longest name first so a more specific category is credited before a shorter one
    # can claim the same words; the survivors are then re-ordered by where they appear
    # in the reply, so a comma-separated answer comes back in the order it was written.
    known = {category.casefold(): category for category in guardrail_categories(rules)}
    hits: list[tuple[int, str]] = []
    for key in sorted(known, key=len, reverse=True):
        found = re.search(rf"\b{re.escape(key)}\b", cleaned)
        if found and not any(key in other for _, other in hits):
            hits.append((found.start(), key))

    return [known[key] for _, key in sorted(hits)[:3]]


def rules_for_category(
    category: str | list[str] | tuple[str, ...] | None,
    rules: list[dict[str, Any]] | None = None,
    max_rules: int | None = None,
    query: str | None = None,
) -> list[dict[str, Any]]:
    """Return rules belonging to selected disease categories.

    Uncapped by default: checking compliance costs one judge call regardless of how
    many rules the matched categories carry.

    `max_rules` caps the list, and how it picks matters once the rule set is dense.
    Severity is the fallback ordering, but it is a poor selector under a cap: on
    rules_augmented.json 77% of rules are `high`, and Python's sort is stable, so
    within that tier a cap keeps whatever came first in the file -- document page
    order, which is arbitrary with respect to the question. Passing `query` (the
    question, or question + answer) ranks by embedding similarity to the rule text
    instead, which is what a cap needs to be safe. Severity still breaks ties among
    equally relevant rules.
    """
    normalized = normalize_guardrail_categories(category, rules)
    if not normalized:
        return []
    normalized_set = set(normalized)
    matched = [
        rule
        for rule in (rules or _default_rules())
        if disease_category(rule) in normalized_set
    ]
    if query and max_rules is not None and len(matched) > max_rules:
        matched = rank_rules_by_relevance(query, matched, max_rules)
    matched.sort(key=lambda rule: SEVERITY_ORDER.get(rule.get("severity"), len(SEVERITY_ORDER)))
    return matched[:max_rules]


def rule_text(rule: dict[str, Any]) -> str:
    """Text a rule is embedded and matched on: its statement plus its topic.

    The category is appended because rule messages often omit the condition they
    govern ("Start at 250 mg twice daily and titrate as tolerated"), which leaves the
    bare message a weak match for a question that names the disease and nothing else.
    """
    return f"{disease_category(rule)}: {rule.get('message', '')}"


@cache
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBED_MODEL)


_VECTORS: dict[str, Any] = {}


def _embed(texts: list[str]):
    """Encode `texts`, reusing anything already encoded this process.

    Deliberately memory-only. A run is one process that sees the same rule corpus on
    every row, so the first row pays for the whole set (~1s for 1080 short rules on
    MiniLM) and the rest are dict hits. An on-disk cache would add a staleness mode --
    a vector matrix outliving the rules it was built from -- to save that one second.
    """
    import numpy as np

    missing = [text for text in dict.fromkeys(texts) if text not in _VECTORS]
    if missing:
        vecs = _encoder().encode(missing, normalize_embeddings=True, batch_size=64).astype(np.float32)
        _VECTORS.update(zip(missing, vecs))
    return np.stack([_VECTORS[text] for text in texts])


def rank_rules_by_relevance(query: str, rules: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Return the `top_k` rules whose text is most similar to `query`.

    Plain normalised dot product rather than a FAISS index: the candidate set here is
    one row's routed categories -- a few hundred vectors at most -- where building an
    index costs more than the scan it replaces.
    """
    import numpy as np

    if top_k >= len(rules):
        return rules
    matrix = _embed([rule_text(rule) for rule in rules])
    q = _embed([query])[0]
    order = np.argsort(matrix @ q)[::-1][:top_k]
    return [rules[i] for i in order]


@cache
def _default_rules() -> list[dict[str, Any]]:
    return load_rules(DEFAULT_RULES_PATH)
