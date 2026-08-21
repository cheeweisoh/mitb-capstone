import re

# Same signal set used to audit dataset/guidelines/guidelines_qa_pairs.csv: committee/workgroup
# tables, methodology sections, references/citations, cover-page metadata, and admin sections
# that carry no answerable clinical content but still clear MIN_PAGE_WORDS and produce a
# plausible-looking (but ungrounded) question when fed to the QA-generation prompt.
_PATTERNS = {
    "committee_list": r"name \| organisation \| role \| contribution|workgroup members|guideline development group|committee members",
    "methodology": r"grade approach to rate certainty|search strategy|literature search|levels? of evidence",
    "conflict_ack": r"conflicts? of interest|acknowledge?ments?",
    "implementation_admin": r"implementation, update and further research|date of next review|guideline review",
    "references_header": r"^\s*(references|bibliography)\b",
    "cover_page": r"ace clinical (guideline|guidance)\s+(first )?published|supplementary guide\s+published",
    "toc_glossary": r"table of contents|list of abbreviations|glossary of terms|\bglossary\b",
}
_COMPILED = {name: re.compile(pat, re.IGNORECASE) for name, pat in _PATTERNS.items()}
_CITATION_RUN_RE = re.compile(r"\b\d{1,3}\.\s+[A-Z][a-zA-Z\-]+\s+[A-Z]{1,3}\b")
# Abbreviation-glossary density: "BP: blood pressure", "HR: heart rate", etc.
# Catches pages that are mostly a glossary but don't use the word "glossary"
# in a form the plain keyword check above would match.
_ABBREVIATION_DEF_RE = re.compile(r"\b[A-Z]{2,6}:\s+[a-z]")


def is_boilerplate_text(text: str, min_citation_run: int = 3, min_abbreviation_defs: int = 5) -> bool:
    """True if text looks like administrative/reference boilerplate rather than
    substantive clinical content. Works on both raw PDF-extracted text and the
    vision-cleaned prose stored in guidelines_qa_pairs.csv's `chunk` column --
    the underlying phrases (committee tables, references headers, cover-page
    metadata) survive both extraction paths."""
    if any(pat.search(text) for pat in _COMPILED.values()):
        return True
    if len(_CITATION_RUN_RE.findall(text)) >= min_citation_run:
        return True
    return len(_ABBREVIATION_DEF_RE.findall(text)) >= min_abbreviation_defs
