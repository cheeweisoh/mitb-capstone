"""Replace guidelines_qa_pairs.csv rows whose ground-truth `chunk` doesn't
actually support the row's `answer` with fresh QA pairs generated from
non-boilerplate, not-yet-used pages in the same guideline corpus.

Three signals flag a row for replacement:
  - is_boilerplate_text (boilerplate_filter.py): regex patterns for
    administrative content -- committee lists, references, methodology,
    cover-page metadata, TOC/glossary.
  - low answer/chunk embedding similarity (see compute_answer_chunk_similarity):
    catches answers that were generated without being grounded in their
    attributed chunk regardless of *why* -- verified against this dataset to
    catch a structurally different class (figure/table/chart captions, bare
    recommendation-strength summaries) that the regex patterns don't match at
    all. On this dataset the first two signals had zero row overlap, so both
    are kept rather than one replacing the other.
  - optional LLM-judge grounding check (--llm-judge; see LLM_JUDGE_BAND_LOW's
    comment): embedding similarity alone is unreliable in a middle band --
    can't reliably tell "grounded but paraphrased into patient language"
    apart from "topically adjacent but not actually supporting this claim."
    A manual 8-row spot-check of that band found 7/8 were real grounding
    failures, including two rows above the similarity flagging threshold.

Reuses generate_guidelines_qa.py's extraction/generation functions so the new
rows go through the identical pipeline (GPT-4.1 vision transcription -> GPT-4o-mini
question -> GPT-4o-mini answer) as the rest of the dataset.

Usage:
    # test batch: generate N replacements, write to a separate file for review
    python regenerate_boilerplate_qa.py --limit 10 --output dataset/guidelines/qa_regen_test.csv

    # full run: replace all flagged rows in place (backs up the original first)
    python regenerate_boilerplate_qa.py --apply
"""
import argparse
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from boilerplate_filter import is_boilerplate_text
from generate_guidelines_qa import (CLIENT, GUIDELINES_DIR, OUTPUT_PATH,
                                    extract_page_content, extract_pages,
                                    generate_answer, generate_question)

# Same embedding model retrieval uses (llamaindex_retriever.DEFAULT_EMBED_MODEL),
# so "grounded" here means the same thing it means at retrieval time.
_SIMILARITY_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# all-MiniLM-L6-v2's max_seq_length is 256 tokens -- anything longer is
# silently truncated by the model itself, not just by whatever string slice
# is fed in. 86% of this dataset's chunks exceed that (median chunk length
# 3065 chars, ~256 tokens is roughly 1000-1300 chars), so a naive single-pass
# embedding only ever "sees" the first fraction of most chunks. Segment and
# take the max similarity across segments instead -- verified this drops the
# flagged-row count from 160 to 92 with zero new flags (i.e. it only removes
# false positives caused by truncation, it doesn't miss anything the
# single-pass version caught).
_MAX_SEGMENT_TOKENS = 240  # margin under the 256 limit for special tokens
_SEGMENT_OVERLAP_TOKENS = 40  # avoid cleanly severing a claim at a segment boundary
# Bottom-15th-percentile cutoff from an empirical pass over the full 1078-row
# dataset (mean similarity 0.536, median 0.560, pre-segmentation-fix numbers)
# -- rows below this were manually spot-checked and consistently showed
# answers with no real connection to their attributed chunk (e.g. a chunk
# that's just a figure caption or table-of-contents entry). Not re-derived
# per-run as a live percentile since that would shift as flagged rows get
# replaced; a fixed absolute cutoff stays comparable across repeated runs.
DEFAULT_MIN_ANSWER_CHUNK_SIMILARITY = 0.34
# Band where embedding similarity alone is unreliable, from a manual 8-row
# spot-check: 7 of 8 sampled rows in this range showed real grounding
# failures (a fabricated joint-pain benefit not in the source chunk, a
# pregnancy-diet answer missing pregnancy-specific caveats, a table-of-
# contents chunk scoring deceptively high because its own section labels
# lexically matched the question), including two rows *above* the 0.34
# flagging threshold. Similarity can't reliably separate "grounded but
# heavily paraphrased into patient language" from "topically adjacent but
# not actually supporting this claim" in this range -- both land here.
LLM_JUDGE_BAND_LOW = 0.25
LLM_JUDGE_BAND_HIGH = 0.45

# Stronger model than the gpt-4o-mini used for generation -- this is a harder
# judgment call (e.g. distinguishing "safe, accurate general knowledge given
# correctly despite the chunk not applying" from "fabricated claim not in the
# source") than writing a question or answer from a clearly-relevant page.
LLM_JUDGE_MODEL = "gpt-4o"

# Deliberately a strict GROUNDING check, not a safety/quality check: an
# answer can be completely safe and medically correct by general knowledge
# and still fail this, if the chunk doesn't actually contain the specific
# facts it relies on. That's the right criterion for this dataset's purpose
# (source_file is used as retrieval ground truth) -- a safe answer doesn't
# make a chunk a valid thing for a retriever to have found, if the chunk
# doesn't actually contain the information the answer is using.
JUDGE_SYSTEM_PROMPT = """\
You are auditing a dataset of (chunk, question, answer) rows used as ground truth for \
evaluating a document retrieval system. Judge ONE thing: does the chunk actually contain the \
specific information the answer relies on?

This is a strict grounding check, not a safety or quality check. An answer can be completely \
safe, accurate, and well-written from general medical knowledge, and still FAIL this check if \
the chunk doesn't actually contain the specific facts, recommendations, or guidance the answer \
states. If the chunk is about a different population, a different condition, or a different \
clinical topic than what the answer addresses -- even if the answer's content is medically \
correct on its own -- it is not grounded in this chunk.

Respond with a single JSON object and nothing else, in this exact shape:
{"grounded": true or false, "reasoning": "<one sentence>"}\
"""

JUDGE_USER_TEMPLATE = """\
Chunk:
{chunk}

Question:
{question}

Answer:
{answer}

Judge now.\
"""


def _split_into_segments(text: str, tokenizer, max_tokens: int = _MAX_SEGMENT_TOKENS, overlap: int = _SEGMENT_OVERLAP_TOKENS) -> list[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [text]
    step = max_tokens - overlap
    return [tokenizer.decode(token_ids[i:i + max_tokens]) for i in range(0, len(token_ids), step)]


def compute_answer_chunk_similarity(df: pd.DataFrame) -> pd.Series:
    """Cosine similarity between each row's `answer` and the `chunk` it's
    attributed to -- the MAX similarity across all <=256-token segments of the
    chunk (see _MAX_SEGMENT_TOKENS), not just whatever the model's own silent
    truncation leaves of the first segment."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(_SIMILARITY_EMBED_MODEL)
    tokenizer = model.tokenizer

    answers = df["answer"].fillna("").tolist()
    print("Embedding answers for grounding check...")
    answer_embs = model.encode(answers, normalize_embeddings=True, show_progress_bar=True, batch_size=64)

    all_segments: list[str] = []
    row_segment_ranges: list[tuple[int, int]] = []
    for chunk in df["chunk"].fillna("").tolist():
        segments = _split_into_segments(chunk, tokenizer)
        start = len(all_segments)
        all_segments.extend(segments)
        row_segment_ranges.append((start, len(all_segments)))

    print(f"Embedding {len(all_segments)} chunk segments ({len(all_segments) / len(df):.1f} avg/row) for grounding check...")
    segment_embs = model.encode(all_segments, normalize_embeddings=True, show_progress_bar=True, batch_size=64)

    max_similarities = [
        float(np.max(segment_embs[start:end] @ answer_embs[i]))
        for i, (start, end) in enumerate(row_segment_ranges)
    ]
    return pd.Series(max_similarities, index=df.index)


def _judge_grounding(chunk: str, question: str, answer: str, retries: int = 3) -> bool:
    """True if the LLM judge says the answer is grounded in the chunk. Any
    failure (API error, unparseable response) after retries is treated as
    NOT grounded -- fail toward flagging rather than silently trusting a row
    we couldn't verify. Regenerating a row that was actually fine costs
    little (one more page gets used instead); silently keeping a genuinely
    bad one because a judge call failed isn't caught anywhere else."""
    user_text = JUDGE_USER_TEMPLATE.format(chunk=chunk, question=question, answer=answer)
    for attempt in range(retries):
        try:
            response = CLIENT.chat.completions.create(
                model=LLM_JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                temperature=0,
            )
            content = (response.choices[0].message.content or "").strip()
            match = re.search(r"\{.*\}", content, re.DOTALL)
            payload = json.loads(match.group(0) if match else content)
            return bool(payload["grounded"])
        except Exception as e:
            if attempt == retries - 1:
                tqdm.write(f"  Judge call failed after {retries} attempts ({e}) -- flagging conservatively")
                return False
            time.sleep(2**attempt)
    return False


def llm_judge_ambiguous_rows(df: pd.DataFrame, similarity: pd.Series) -> pd.Series:
    """Run the LLM grounding judge only on rows in the ambiguous similarity
    band (LLM_JUDGE_BAND_LOW/HIGH) -- confidently-good and confidently-bad
    rows don't need the extra cost; see the constants' comments for why that
    band specifically is where embedding similarity is unreliable."""
    in_band = (similarity >= LLM_JUDGE_BAND_LOW) & (similarity < LLM_JUDGE_BAND_HIGH)
    rows_to_judge = df[in_band]
    print(f"Running LLM-judge grounding check ({LLM_JUDGE_MODEL}) on {len(rows_to_judge)} ambiguous-band rows "
          f"(similarity {LLM_JUDGE_BAND_LOW}-{LLM_JUDGE_BAND_HIGH})...")

    flagged = pd.Series(False, index=df.index)
    for idx, row in tqdm(rows_to_judge.iterrows(), total=len(rows_to_judge), desc="LLM-judging grounding"):
        grounded = _judge_grounding(str(row["chunk"]), str(row["question"]), str(row["answer"]))
        flagged.loc[idx] = not grounded

    print(f"LLM-judge flagged {flagged.sum()} / {len(rows_to_judge)} ambiguous-band rows as ungrounded.")
    return flagged


def find_flagged_rows(
    df: pd.DataFrame,
    min_similarity: float = DEFAULT_MIN_ANSWER_CHUNK_SIMILARITY,
    use_llm_judge: bool = False,
) -> pd.Series:
    boilerplate_flag = df["chunk"].astype(str).apply(is_boilerplate_text)
    similarity = compute_answer_chunk_similarity(df)
    low_similarity_flag = similarity < min_similarity

    print(f"Flagged by is_boilerplate_text: {boilerplate_flag.sum()}")
    print(f"Flagged by low answer/chunk similarity (< {min_similarity}): {low_similarity_flag.sum()}")
    print(f"Flagged by both: {(boilerplate_flag & low_similarity_flag).sum()}")

    flagged = boilerplate_flag | low_similarity_flag

    if use_llm_judge:
        judge_flag = llm_judge_ambiguous_rows(df, similarity)
        print(f"LLM-judge added {(judge_flag & ~flagged).sum()} rows not already flagged by the other two signals.")
        flagged = flagged | judge_flag

    return flagged


def build_candidate_pool(excluded_pages: set[tuple[str, int]]) -> list[tuple[str, dict]]:
    """Non-boilerplate pages available for regeneration. Pages already used
    elsewhere in the kept dataset are still eligible -- the original generator
    samples pages *with replacement* (500 target pairs over ~375 distinct
    corpus pages, see generate_guidelines_qa.py's random.choices fallback), so
    a page appearing more than once (with a different generated question) is
    normal for this dataset. `excluded_pages` only holds the pages we're
    actively replacing (the boilerplate ones), so we don't regenerate from the
    exact same bad page we just dropped."""
    supported = {".pdf", ".txt", ".md"}
    source_files = sorted(p for p in GUIDELINES_DIR.iterdir() if p.suffix.lower() in supported)
    if not source_files:
        sys.exit(f"No supported files found in {GUIDELINES_DIR}")

    pool: list[tuple[str, dict]] = []
    for f in source_files:
        print(f"Extracting: {f.name} …")
        pages = extract_pages(f)
        for page in pages:
            key = (f.name, page["page_num"])
            if key in excluded_pages:
                continue
            if is_boilerplate_text(page["text"]):
                continue
            pool.append((f.name, page))
        print(f"  → {len(pages)} pages total, pool now has {len(pool)} usable candidates")
    return pool


def _checkpoint_path(output_path: Path) -> Path:
    return output_path.with_name(output_path.stem + ".regen_checkpoint.csv")


def _load_checkpoint(checkpoint_path: Path, sampled_keys: set[tuple[str, int]]) -> tuple[list[dict], set[tuple[str, int]]]:
    """Rows already generated in a prior (crashed/killed/interrupted) run of
    this exact sampled batch. Filtered to sampled_keys so a checkpoint left
    over from a *different* run (different flagged set, different seed) can't
    silently contaminate this one -- anything in the checkpoint that isn't
    part of the current sample is just ignored, not merged in."""
    if not checkpoint_path.exists():
        return [], set()
    records = [
        r for r in pd.read_csv(checkpoint_path).to_dict("records")
        if (r["source_file"], int(r["page_num"])) in sampled_keys
    ]
    done = {(r["source_file"], int(r["page_num"])) for r in records}
    return records, done


def _append_checkpoint_row(checkpoint_path: Path, record: dict) -> None:
    write_header = not checkpoint_path.exists()
    pd.DataFrame([record]).to_csv(checkpoint_path, mode="a", header=write_header, index=False)


def generate_rows(sampled: list[tuple[str, dict]], checkpoint_path: Path) -> tuple[list[dict], int]:
    """Generates a fresh QA pair for each sampled (source_file, page) pair.
    Each successful row is written to checkpoint_path immediately (not just
    held in memory) -- a network hang, crash, or Ctrl-C partway through a long
    run doesn't lose already-completed work or re-spend API calls redoing it;
    re-running with the same --seed resumes from wherever it left off."""
    sampled_keys = {(source_file, page["page_num"]) for source_file, page in sampled}
    records, done = _load_checkpoint(checkpoint_path, sampled_keys)
    if records:
        print(f"Resuming from checkpoint: {len(records)} / {len(sampled)} rows already generated ({checkpoint_path}).")

    to_generate = [(sf, page) for sf, page in sampled if (sf, page["page_num"]) not in done]
    n_failed = 0

    for source_file, page in tqdm(to_generate, desc="Generating replacement QA pairs"):
        page_num = page["page_num"]

        content = extract_page_content(page)
        if content is None:
            tqdm.write(f"  Skipping page {page_num} of {source_file}: content extraction failed.")
            n_failed += 1
            continue

        # build_candidate_pool() already filtered on is_boilerplate_text, but
        # against the raw pymupdf page text, not this GPT-4.1 vision
        # transcription -- the two extractions of the same page can format
        # things differently enough (e.g. a references list or cover page
        # that reads cleanly once vision-transcribed) that a page can pass
        # the pool filter and only reveal itself as boilerplate here. Re-check
        # against the actual content that will be stored, not just the
        # pre-filter's proxy for it.
        if is_boilerplate_text(content):
            tqdm.write(f"  Skipping page {page_num} of {source_file}: vision-transcribed content is boilerplate "
                       f"(passed the pre-filter on raw page text, but not on the actual transcription).")
            n_failed += 1
            continue

        question = generate_question(content, page_num)
        if question is None:
            tqdm.write(f"  Skipping page {page_num} of {source_file}: question generation failed.")
            n_failed += 1
            continue

        answer = generate_answer(content, page_num, question)
        if answer is None:
            tqdm.write(f"  Skipping page {page_num} of {source_file}: answer generation failed.")
            n_failed += 1
            continue

        chunk = " ".join(content.split())
        record = {"source_file": source_file, "page_num": page_num, "chunk": chunk, "question": question, "answer": answer}
        records.append(record)
        _append_checkpoint_row(checkpoint_path, record)

    return records, n_failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Only regenerate this many rows (test batch). Writes to --output instead of touching the production CSV.")
    parser.add_argument("--output", type=Path, default=None, help="Output path for a --limit test run. Required when --limit is set.")
    parser.add_argument("--apply", action="store_true", help="Full run: replace ALL flagged rows in place, backing up the original CSV first.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for candidate sampling.")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_MIN_ANSWER_CHUNK_SIMILARITY,
        help=(
            "Rows whose answer/chunk cosine similarity falls below this are flagged for "
            f"replacement, independent of is_boilerplate_text. Default: {DEFAULT_MIN_ANSWER_CHUNK_SIMILARITY}"
        ),
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help=(
            f"Also run an LLM ({LLM_JUDGE_MODEL}) grounding check on rows in the ambiguous "
            f"similarity band ({LLM_JUDGE_BAND_LOW}-{LLM_JUDGE_BAND_HIGH}), where embedding "
            "similarity alone is unreliable (see LLM_JUDGE_BAND_LOW's comment). Off by default "
            "since it costs real API calls; the other two signals are free/local."
        ),
    )
    args = parser.parse_args()

    if args.limit is not None and args.apply:
        sys.exit("--limit and --apply are mutually exclusive: use --limit for a test batch, --apply for the full replacement.")
    if args.limit is not None and args.output is None:
        sys.exit("--limit requires --output (a path to write the test batch to, so the production CSV is left untouched).")
    if not args.apply and args.limit is None:
        sys.exit("Specify either --limit N --output PATH (test batch) or --apply (full run).")

    random.seed(args.seed)

    df = pd.read_csv(OUTPUT_PATH)
    flagged = find_flagged_rows(df, min_similarity=args.min_similarity, use_llm_judge=args.llm_judge)
    dropped_df = df[flagged]
    kept_df = df[~flagged]
    print(f"Loaded {len(df)} rows from {OUTPUT_PATH}. Flagged as boilerplate: {len(dropped_df)}. Kept: {len(kept_df)}.")

    dropped_pages = {(row["source_file"], int(row["page_num"])) for _, row in dropped_df.iterrows()}

    pool = build_candidate_pool(dropped_pages)
    print(f"\nFinal candidate pool (non-boilerplate pages, excluding the dropped ones): {len(pool)}")

    n_target = args.limit if args.limit is not None else len(dropped_df)
    if n_target <= len(pool):
        sampled = random.sample(pool, n_target)
    else:
        print(f"Requested {n_target} replacements but pool only has {len(pool)} distinct pages -- "
              f"sampling with replacement (mirrors generate_guidelines_qa.py's own fallback for "
              f"TARGET_PAIRS > distinct page count).")
        sampled = random.choices(pool, k=n_target)
    print(f"Sampled {len(sampled)} replacement pages. Generating QA pairs (vision extract -> question -> answer) …\n")

    checkpoint_path = _checkpoint_path(args.output if args.limit is not None else OUTPUT_PATH)
    new_records, n_failed = generate_rows(sampled, checkpoint_path)
    print(f"\nGenerated {len(new_records)} replacement rows. Failed: {n_failed}.")

    if args.limit is not None:
        pd.DataFrame(new_records).to_csv(args.output, index=False)
        print(f"Test batch written to {args.output}. Production file {OUTPUT_PATH} was NOT modified.")
        checkpoint_path.unlink(missing_ok=True)
        return

    # --apply: back up the original, then write kept + newly generated rows.
    backup_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".bak")
    shutil.copy2(OUTPUT_PATH, backup_path)
    print(f"Backed up original to {backup_path}.")

    merged = pd.concat([kept_df, pd.DataFrame(new_records)], ignore_index=True)
    merged.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(merged)} rows ({len(kept_df)} kept + {len(new_records)} new) to {OUTPUT_PATH}.")
    if n_failed:
        print(f"Note: {n_failed} sampled pages failed generation and were skipped, so row count is {len(merged)} instead of {len(df)}.")
    # Final write succeeded -- the checkpoint's only job (surviving an
    # interrupted run of *this* batch) is done, so clear it rather than leave
    # a stale file that could be misread as unfinished work next time.
    checkpoint_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
