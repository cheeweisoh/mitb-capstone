"""Check whether guidelines_qa_pairs.csv's `source_file` labels are the
natural retrieval target for their `question`, independent of whether the
answer is grounded in the chunk (that's regenerate_boilerplate_qa.py's job).

Motivation: a manual spot-check of "non-hedging retrieval misses" (see
session notes) found the retriever was consistently finding the topically
correct document while the row's labeled source_file was for a DIFFERENT
guideline that only mentions the question's real topic in passing (e.g. a
"Stroke Rehabilitation" page that name-drops hypertension medication as a
comorbidity, from which a pure hypertension-management question got
generated). Recall@k against these rows undercounts real retriever
performance and can't be fixed by touching the retriever.

Two-stage check, only judging where it's needed:
  1. Run the current-default retriever (hybrid dense+BM25, no rerank, no
     router) for every question; source_file already in the retrieved set
     is treated as a hit and skipped (the label is at least retrievable,
     no need to judge it further).
  2. For misses only, ask an LLM judge (gpt-4o) whether the question's core
     clinical concern is actually this chunk's main subject, or just
     mentioned in passing -- the same distinction a human reviewer made by
     hand in the spot-check.

Usage:
    python check_topic_alignment.py [--top-k 5] [--limit N] [--output PATH]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from generate_guidelines_qa import CLIENT

sys.path.insert(0, str(Path(__file__).parent.parent / "rag"))
from llamaindex_retriever import LlamaIndexRagRetriever

DEFAULT_INPUT_PATH = Path("dataset/guidelines/guidelines_qa_pairs.csv")
DEFAULT_OUTPUT_PATH = Path("dataset/guidelines/topic_alignment_flags.csv")
DEFAULT_TOP_K = 5
CHECKPOINT_PATH = Path("dataset/guidelines/topic_alignment_checkpoint.csv")

JUDGE_MODEL = "gpt-4o"

TOPIC_JUDGE_SYSTEM_PROMPT = """\
You are auditing a dataset used as ground truth for evaluating a document retrieval system: a \
retriever is scored correct ONLY if it returns this exact source page for this exact question, \
and scored wrong otherwise. Judge ONE thing: is this source page actually the natural best-match \
document for this question, or does the page just mention the question's topic in passing (e.g. \
as a comorbidity, contraindication, risk factor, or background context) while the page's own main \
subject is a different clinical topic or condition?

A retriever that returns some OTHER, more topically relevant document instead of this one should \
NOT be penalized -- that means this row is mislabeled, not that the retriever failed. Judge only \
whether this page is truly the best-match document for the question as asked, not whether the page \
contains information relevant to the question at all (a page can be relevant without being the \
correct single ground-truth target).

Respond with a single JSON object and nothing else, in this exact shape:
{"topic_match": true or false, "reasoning": "<one sentence>"}\
"""

TOPIC_JUDGE_USER_TEMPLATE = """\
Source page (currently labeled as the ONLY correct retrieval target for the question below):
{chunk}

Question:
{question}

Judge now.\
"""


def _judge_topic_match(chunk: str, question: str, retries: int = 3) -> tuple[bool, str]:
    """True if the judge says this source page is the natural best-match
    target for the question. Fails toward flagging (topic_match=False) so a
    judge-call failure surfaces for manual review rather than silently
    passing a row we couldn't verify."""
    user_text = TOPIC_JUDGE_USER_TEMPLATE.format(chunk=chunk, question=question)
    for attempt in range(retries):
        try:
            response = CLIENT.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": TOPIC_JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                temperature=0,
            )
            content = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            payload = json.loads(match.group(0) if match else content)
            return bool(payload["topic_match"]), str(payload.get("reasoning", ""))
        except Exception as e:
            if attempt == retries - 1:
                tqdm.write(f"  Judge call failed after {retries} attempts ({e}) -- flagging conservatively")
                return False, f"judge call failed: {e}"
            time.sleep(2**attempt)
    return False, "judge call failed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N rows (smoke test).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from dotenv import load_dotenv
    load_dotenv(".env")

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)

    print(f"Loaded {len(df)} rows. Building retriever (hybrid, no rerank, no router -- current default)...")
    retriever = LlamaIndexRagRetriever()

    print(f"Retrieving top-{args.top_k} for every question and checking source_file hit...")
    miss_rows = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="retrieving"):
        results = retriever.retrieve(row["question"], top_k=args.top_k)
        retrieved_sources = [r["source_file"] for r in results]
        if row["source_file"] not in retrieved_sources:
            miss_rows.append((idx, retrieved_sources))

    print(f"{len(miss_rows)}/{len(df)} rows are retrieval misses at top-{args.top_k}. Judging topic alignment...")

    done_idx: set[int] = set()
    if CHECKPOINT_PATH.exists():
        checkpoint_df = pd.read_csv(CHECKPOINT_PATH)
        done_idx = set(checkpoint_df["row_index"].tolist())
        print(f"Resuming from checkpoint: {len(done_idx)} rows already judged.")

    flagged = []
    for idx, retrieved_sources in tqdm(miss_rows, desc="judging"):
        if idx in done_idx:
            continue
        row = df.loc[idx]
        topic_match, reasoning = _judge_topic_match(row["chunk"], row["question"])
        record = {
            "row_index": idx,
            "source_file": row["source_file"],
            "page_num": row["page_num"],
            "question": row["question"],
            "retrieved_sources": json.dumps(retrieved_sources),
            "topic_match": topic_match,
            "reasoning": reasoning,
        }
        pd.DataFrame([record]).to_csv(
            CHECKPOINT_PATH, mode="a" if CHECKPOINT_PATH.exists() else "w",
            header=not CHECKPOINT_PATH.exists(), index=False,
        )
        if not topic_match:
            flagged.append(record)

    if CHECKPOINT_PATH.exists():
        checkpoint_df = pd.read_csv(CHECKPOINT_PATH)
        flagged = checkpoint_df[~checkpoint_df["topic_match"]].to_dict("records")

    flagged_df = pd.DataFrame(flagged)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    flagged_df.to_csv(args.output, index=False)
    CHECKPOINT_PATH.unlink(missing_ok=True)

    print(f"\n{len(flagged_df)}/{len(df)} rows flagged as topic-mislabeled ({len(flagged_df) / len(df):.1%}).")
    print(f"Saved to {args.output}")
    if len(flagged_df):
        print("\nMost frequently mislabeled source_file values:")
        print(flagged_df["source_file"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
