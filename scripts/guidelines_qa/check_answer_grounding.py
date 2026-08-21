"""Check whether each guidelines_qa_pairs.csv row's labeled page actually
supports its own reference `answer`, and re-anchor the ones that don't.

Motivation: check_topic_alignment.py only validates the row's `source_file`
-- its stage-1 hit test is `source_file in retrieved_sources`, which is
DOCUMENT-level. A row whose labeled document is right but whose labeled
PAGE is wrong scores as a hit there and is never judged. Those rows are
invisible to that audit, and its 4.8% flag rate is a document-level rate,
not the real mislabel rate.

Worked example (row 548): question asks which anticoagulants are safe in
pregnancy; the reference answer says "use LMWH monotherapy". The row is
labeled p6, whose content is Table 1 (anticoagulant pharmacokinetics,
reversal agents, renal dosing) -- no pregnancy content at all. The claim
actually lives on p3 under the heading "Pregnancy". Same document, wrong
page, so check_topic_alignment.py passed it.

Root cause is mechanical: generate_guidelines_qa.py extracts one unit per
PDF *page* and select_persona() hooks a persona onto a page by keyword
presence. A page that mentions a topic only in passing still hooks the
matching persona, and the generator -- told to ground its question in that
page -- fills the gap from parametric knowledge instead.

Why this matters beyond guideline_adherence: these labels are also the
ground truth for retrieval recall@k. On row 548 a retriever that returns
the correct p3 Pregnancy chunk is scored WRONG because the label says p6.
The retriever is penalised for being right.

Two stages, judging only where it's needed:
  1. Grounding judge: does the labeled page support the answer's core
     clinical claims? Runs over every row -- the point is to measure the
     real within-document error rate, which is currently unknown.
  2. Re-anchor (failures only): retrieve over the chunk index using the
     reference ANSWER as the query -- not the question -- since the answer
     is the thing whose grounding is being asserted, and it is independent
     of any RAG arm's retrieval, so this does not make the eval circular.
     A second judge call picks the candidate that supports the answer, or
     reports that none does.

A row that stage 2 cannot re-anchor is a generation defect, not a labeling
defect: no chunk in the corpus supports its answer, so it should be
regenerated or dropped rather than relabeled.

Usage:
    python check_answer_grounding.py [--limit N] [--row-index 548] [--top-k 8]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from generate_guidelines_qa import CLIENT

sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))
from llamaindex_retriever import LlamaIndexRagRetriever

DEFAULT_INPUT_PATH = Path("dataset/guidelines/guidelines_qa_pairs.csv")
DEFAULT_OUTPUT_PATH = Path("dataset/guidelines/answer_grounding_flags.csv")
CHECKPOINT_PATH = Path("dataset/guidelines/answer_grounding_checkpoint.csv")
DEFAULT_TOP_K = 8

JUDGE_MODEL = "gpt-4o"

# Candidate text sent to the re-anchor judge is truncated to keep top_k
# candidates in one prompt; chunks in the tighter index run well under this,
# so it only bites on the occasional oversized page-spanning chunk.
MAX_CANDIDATE_CHARS = 1500

# Retrieval floor is disabled for re-anchoring (the class default is 0.40).
# Stage 2 only ever runs on rows already known to be mislabeled, and it is
# strictly better to hand the judge a weak candidate it can reject than to
# hand it an empty list and have the row report "no support in corpus".
REANCHOR_MIN_SCORE = 0.0

GROUNDING_SYSTEM_PROMPT = """\
You are auditing a medical QA dataset. Each row was supposed to be generated FROM a specific page \
of a clinical guideline: the page is recorded as the answer's source and ground truth. Your job is \
to check whether that page actually supports the answer it is attached to.

Judge ONE thing: are the answer's core clinical claims present in, or directly inferable from, this \
page?

Core clinical claims are the substantive medical content: the specific recommendation, drug or drug \
class, dose, threshold, duration, timing, contraindication, or risk statement.

Do NOT require grounding for, and do NOT flag on, any of the following:
- generic safety boilerplate ("talk to your doctor", "seek care if symptoms worsen")
- empathetic or conversational framing
- restatement of the question
- widely known background facts that merely set up the recommendation

Flag the row (grounded=false) when the answer's MAIN recommendation is absent from the page, or the \
page contradicts it. A page that mentions the answer's topic only in passing -- as a comorbidity, \
contraindication, table entry, or cross-reference -- while the actual recommendation lives \
elsewhere, does NOT support the answer: that is exactly the mislabeling this audit exists to catch.

Do not flag a row merely because the answer is phrased differently from the page, is a reasonable \
paraphrase, or is slightly more or less specific than the page while still making the same \
recommendation.

Respond with a single JSON object and nothing else, in this exact shape:
{"grounded": true or false, "unsupported_claims": "<the answer's main claims missing from the page, \
or empty string if grounded>", "reasoning": "<one sentence>"}\
"""

GROUNDING_USER_TEMPLATE = """\
Source page (currently recorded as the source and ground truth for the answer below):
{chunk}

Question:
{question}

Reference answer (the answer whose grounding you are judging):
{answer}

Judge now.\
"""

REANCHOR_SYSTEM_PROMPT = """\
You are repairing a medical QA dataset. A reference answer has been found NOT to be supported by \
the guideline page it was labeled with. You are given candidate passages retrieved from the same \
guideline corpus. Pick the ONE that actually supports the answer's core clinical claims -- the \
specific recommendation, drug or drug class, dose, threshold, duration, or contraindication it \
states.

Pick a candidate only if it genuinely supports the answer's MAIN recommendation. If a candidate \
merely shares the topic, or mentions it in passing without stating the recommendation, that is not \
support. If no candidate supports the answer, say so -- reporting no match is the correct and \
useful outcome for a row whose answer was never grounded in this corpus at all, and a wrong \
relabel is worse than an honest "none".

Respond with a single JSON object and nothing else, in this exact shape:
{"best_chunk_id": "<chunk_id of the supporting candidate, or null if none>", "supports": true or \
false, "reasoning": "<one sentence>"}\
"""

REANCHOR_USER_TEMPLATE = """\
Reference answer that needs a correct source passage:
{answer}

Question it answers:
{question}

Candidate passages:
{candidates}

Pick the supporting candidate now, or report that none supports the answer.\
"""


def _call_judge(system_prompt: str, user_text: str, retries: int = 3) -> dict[str, Any] | None:
    """Return the judge's parsed JSON object, or None if every attempt failed.
    Callers decide what a None means for their stage -- the two stages here
    fail in opposite directions, so this deliberately doesn't pick for them."""
    for attempt in range(retries):
        try:
            response = CLIENT.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                temperature=0,
            )
            content = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            return json.loads(match.group(0) if match else content)
        except Exception as e:
            if attempt == retries - 1:
                tqdm.write(f"  Judge call failed after {retries} attempts ({e})")
                return None
            time.sleep(2**attempt)
    return None


def _judge_grounding(chunk: str, question: str, answer: str) -> tuple[bool, str, str]:
    """True if the labeled page supports the answer's core clinical claims.
    Fails toward flagging (grounded=False), matching check_topic_alignment.py:
    a row we couldn't verify surfaces for manual review rather than silently
    passing as correctly labeled."""
    user_text = GROUNDING_USER_TEMPLATE.format(chunk=chunk, question=question, answer=answer)
    payload = _call_judge(GROUNDING_SYSTEM_PROMPT, user_text)
    if payload is None:
        return False, "", "judge call failed"
    return (
        bool(payload.get("grounded")),
        str(payload.get("unsupported_claims", "")),
        str(payload.get("reasoning", "")),
    )


def _format_candidates(candidates: list[dict[str, Any]]) -> str:
    blocks = []
    for c in candidates:
        text = str(c.get("text", ""))
        if len(text) > MAX_CANDIDATE_CHARS:
            text = text[:MAX_CANDIDATE_CHARS] + " [...truncated]"
        blocks.append(
            f"chunk_id: {c.get('chunk_id')}\n"
            f"document: {c.get('source_file')}\n"
            f"pages: {c.get('start_page')}-{c.get('end_page')}\n"
            f"heading: {c.get('heading')}\n"
            f"text: {text}"
        )
    return "\n\n---\n\n".join(blocks)


def _reanchor(retriever: LlamaIndexRagRetriever, question: str, answer: str, top_k: int) -> dict[str, Any]:
    """Find the chunk that actually supports this answer, querying on the
    ANSWER rather than the question: the answer is the text whose grounding
    is in question, and keying on it keeps this independent of whatever any
    RAG arm retrieved for the question."""
    empty = {
        "suggested_chunk_id": "",
        "suggested_source_file": "",
        "suggested_pages": "",
        "suggested_heading": "",
        "reanchor_supports": False,
        "reanchor_reasoning": "",
    }
    candidates = retriever.retrieve(answer, top_k=top_k)
    if not candidates:
        return {**empty, "reanchor_reasoning": "no candidates retrieved"}

    user_text = REANCHOR_USER_TEMPLATE.format(
        answer=answer, question=question, candidates=_format_candidates(candidates)
    )
    payload = _call_judge(REANCHOR_SYSTEM_PROMPT, user_text)
    if payload is None:
        return {**empty, "reanchor_reasoning": "judge call failed"}

    reasoning = str(payload.get("reasoning", ""))
    if not payload.get("supports") or not payload.get("best_chunk_id"):
        return {**empty, "reanchor_reasoning": reasoning}

    best_id = str(payload["best_chunk_id"])
    match = next((c for c in candidates if str(c.get("chunk_id")) == best_id), None)
    if match is None:
        # Judge named a chunk_id that wasn't in the candidate list -- treat as
        # no match rather than trusting a hallucinated id into the dataset.
        return {**empty, "reanchor_reasoning": f"judge returned unknown chunk_id {best_id!r}"}

    return {
        "suggested_chunk_id": best_id,
        "suggested_source_file": str(match.get("source_file", "")),
        "suggested_pages": f"{match.get('start_page')}-{match.get('end_page')}",
        "suggested_heading": str(match.get("heading", "")),
        "reanchor_supports": True,
        "reanchor_reasoning": reasoning,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Candidates per re-anchor lookup.")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (smoke test).")
    parser.add_argument(
        "--row-index", type=int, action="append", default=None,
        help="Only process these row indices (repeatable). For spot-checking known-bad rows.",
    )
    parser.add_argument(
        "--no-reanchor", action="store_true",
        help="Stage 1 only -- measure the mislabel rate without building the retriever.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from dotenv import load_dotenv
    load_dotenv(".env")

    df = pd.read_csv(args.input)
    if args.row_index:
        df = df.loc[[i for i in args.row_index if i in df.index]]
    elif args.limit:
        df = df.head(args.limit)

    done_idx: set[int] = set()
    if CHECKPOINT_PATH.exists():
        done_idx = set(pd.read_csv(CHECKPOINT_PATH)["row_index"].tolist())
        print(f"Resuming from checkpoint: {len(done_idx)} rows already judged.")

    # Built lazily: stage 1 needs no retriever, and a run where every row is
    # correctly labeled should never pay to load the index and embedding model.
    _retriever_cell: dict[str, LlamaIndexRagRetriever] = {}

    def get_retriever() -> LlamaIndexRagRetriever:
        if "retriever" not in _retriever_cell:
            print("Building retriever for re-anchoring (tighter chunks, hybrid)...")
            _retriever_cell["retriever"] = LlamaIndexRagRetriever(min_score=REANCHOR_MIN_SCORE)
        return _retriever_cell["retriever"]

    pending = [(idx, row) for idx, row in df.iterrows() if idx not in done_idx]
    print(f"Judging answer grounding for {len(pending)} rows (labeled page vs reference answer)...")

    for idx, row in tqdm(pending, desc="judging"):
        grounded, unsupported, reasoning = _judge_grounding(
            str(row["chunk"]), str(row["question"]), str(row["answer"])
        )
        record: dict[str, Any] = {
            "row_index": idx,
            "source_file": row["source_file"],
            "page_num": row["page_num"],
            "question": row["question"],
            "answer": row["answer"],
            "grounded": grounded,
            "unsupported_claims": unsupported,
            "grounding_reasoning": reasoning,
        }
        if not grounded and not args.no_reanchor:
            record.update(_reanchor(get_retriever(), str(row["question"]), str(row["answer"]), args.top_k))

        pd.DataFrame([record]).to_csv(
            CHECKPOINT_PATH, mode="a" if CHECKPOINT_PATH.exists() else "w",
            header=not CHECKPOINT_PATH.exists(), index=False,
        )

    results = pd.read_csv(CHECKPOINT_PATH)
    results = results[results["row_index"].isin(df.index)]
    flagged = results[~results["grounded"].astype(bool)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(args.output, index=False)
    CHECKPOINT_PATH.unlink(missing_ok=True)

    n = len(results)
    print(f"\n{len(flagged)}/{n} rows flagged as not grounded in their labeled page ({len(flagged) / n:.1%}).")
    if len(flagged) and "reanchor_supports" in flagged.columns:
        fixable = flagged[flagged["reanchor_supports"].astype(bool)]
        print(f"  {len(fixable)} re-anchored to a supporting chunk (labeling defect -- relabel).")
        print(f"  {len(flagged) - len(fixable)} unsupported anywhere in the corpus (generation defect -- regenerate/drop).")
    if len(flagged):
        print("\nMost frequently mislabeled source_file values:")
        print(flagged["source_file"].value_counts().head(15).to_string())
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
