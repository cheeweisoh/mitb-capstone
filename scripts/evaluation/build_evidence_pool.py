"""Build the per-question evidence pool that evaluate.py judges guideline_adherence against.

Replaces the single "oracle chunk" (the chunk a QA pair was generated from) with a
small retrieved pool from the same source document. The oracle chunk assumes the
question is answerable *from* that chunk; when the QA generator wrote an
out-of-scope question (e.g. a question about a 70-year-old generated from the
paediatric supplement), a correct answer citing the right section of the same PDF
was scored as "extrapolating beyond the provided guidance".

The pool is keyed on the question and the question only, so it is identical for
every arm and stays stable when new arms are added -- an arm is never judged
against evidence derived from its own retrieval.

Usage:
    python scripts/evaluation/build_evidence_pool.py
    python scripts/evaluation/build_evidence_pool.py --top-k 12 --out other_pool.csv
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DEFAULT_QA_PATH = Path("dataset/guidelines/guidelines_qa_pairs.csv")
DEFAULT_CHUNKS_PATH = Path("dataset/rag/rag_chunks_v2.csv")
DEFAULT_OUT_PATH = Path("dataset/rag/evidence_pool.csv")
# Matches the corpus the RAG arms retrieve from, so a chunk an arm cited is
# representable in the pool. Changing the chunks CSV means deleting the cached
# .npy beside it (the cache is invalidated on row count, not content).
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# ~45% of a median document's 44 chunks. Deliberately generous: the questions are
# colloquial patient phrasings ("my mom has been feeling really down") and embed
# poorly against clinical guideline prose, so the section that actually governs
# the case can rank well down the list -- the older-adult section this was built
# to surface ranks 13th for its own question. Since retrieval is already hard
# filtered to one document, a wide top_k costs only judge context, and a
# representative slice of the right guideline beats a sharp keyhole into it.
# No min-score floor, for the same reason: a threshold can empty the pool
# entirely, which is the failure being fixed here.
DEFAULT_TOP_K = 20
# Judge-prompt budget, measured on excerpt text. Entries are kept
# highest-similarity first; the oracle chunk always survives (see build_pool).
MAX_POOL_CHARS = 20000


def _embed_chunks(chunks: pd.DataFrame, chunks_path: Path, model: SentenceTransformer) -> np.ndarray:
    """Embed every chunk once, cached to a .npy beside the chunks CSV."""
    cache = chunks_path.with_suffix(".embeddings.npy")
    if cache.exists():
        vecs = np.load(cache)
        if len(vecs) == len(chunks):
            return vecs
        print(f"{cache.name} has {len(vecs)} rows, CSV has {len(chunks)} -- re-embedding.")
    vecs = model.encode(
        chunks.text.tolist(), normalize_embeddings=True, show_progress_bar=True, batch_size=64
    ).astype(np.float32)
    np.save(cache, vecs)
    return vecs


def _norm_source(name: str) -> str:
    """Match key for source_file across the QA pairs and the chunk corpus.

    The same guideline is filed under two names -- 'Management of chronic
    coronary syndrome (Mar 2025).pdf' in the QA pairs, '... (Mar 2025) (1).pdf'
    in the chunk corpus -- which silently left 58 rows with a one-chunk pool.
    Strips a trailing duplicate-download '(N)' suffix and case/space noise.
    Capped at two digits so a filename legitimately ending in a year -- '(2025)'
    -- isn't collapsed into a different document's name."""
    stem = re.sub(r"\.pdf$", "", str(name), flags=re.I)
    stem = re.sub(r"\s*\(\d{1,2}\)\s*$", "", stem)
    return re.sub(r"\s+", " ", stem).strip().lower()


def _format_entry(label: str, source_file: str, pages: str, heading: str, text: str) -> str:
    head = f"[{label}] {source_file} {pages}"
    if isinstance(heading, str) and heading.strip():
        head += f" | {heading.strip()}"
    return f"{head}\n{text.strip()}"


def build_pool(
    row: pd.Series,
    chunks: pd.DataFrame,
    chunk_vecs: np.ndarray,
    q_vec: np.ndarray,
    top_k: int,
) -> dict:
    """Top-k chunks of row.source_file by cosine to the question, plus the oracle chunk.

    The oracle chunk goes in last and carries no "[Oracle source]" marker: it is
    the chunk the question was written from, which is exactly the assumption that
    breaks on mis-anchored rows, so it gets no authority over the retrieved
    evidence -- it is just one more excerpt the judge may use.
    """
    mask = (chunks._norm_source == _norm_source(row.source_file)).to_numpy()
    picked = []  # (chunk_id, source_file, pages, heading, text), most similar first

    if mask.any():
        idx = np.flatnonzero(mask)
        sims = chunk_vecs[idx] @ q_vec
        for i in idx[np.argsort(-sims)][:top_k]:
            c = chunks.iloc[i]
            picked.append((c.chunk_id, c.source_file, f"p{c.start_page}-{c.end_page}", c.heading, c.text))

    oracle = row.get("chunk")
    if isinstance(oracle, str) and oracle.strip():
        picked.append(("__oracle__", row.source_file, f"p{row.get('page_num')}", "", oracle))

    # Trim from the tail (lowest similarity) but never drop the oracle chunk.
    # Labels are assigned only after trimming, so they always run G1..Gn with no
    # gaps -- numbering before the trim left holes that read to the judge as
    # excerpts withheld from it.
    while len(picked) > 1 and sum(len(p[4]) for p in picked) > MAX_POOL_CHARS:
        picked.pop(-2 if picked[-1][0] == "__oracle__" else -1)

    entries = [
        _format_entry(f"G{i}", sf, pages, heading, text)
        for i, (_, sf, pages, heading, text) in enumerate(picked, 1)
    ]
    return {
        "question": row.question,
        "source_file": row.source_file,
        "pool_context": "\n\n".join(entries),
        "pool_chunk_ids": "|".join(p[0] for p in picked),
        "n_pool_chunks": len(picked),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--qa", type=Path, default=DEFAULT_QA_PATH, help="CSV with question, source_file, chunk")
    ap.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = ap.parse_args()

    qa = pd.read_csv(args.qa).drop_duplicates(subset="question")
    missing = {"question", "source_file"} - set(qa.columns)
    if missing:
        raise ValueError(f"{args.qa} is missing columns: {missing}")

    chunks = pd.read_csv(args.chunks)
    chunks["_norm_source"] = chunks.source_file.map(_norm_source)
    model = SentenceTransformer(EMBED_MODEL)
    chunk_vecs = _embed_chunks(chunks, args.chunks, model)

    q_vecs = model.encode(
        qa.question.tolist(), normalize_embeddings=True, show_progress_bar=True, batch_size=64
    ).astype(np.float32)

    unknown = {sf for sf in qa.source_file if _norm_source(sf) not in set(chunks._norm_source)}
    if unknown:
        print(f"WARNING: {len(unknown)} source_file(s) in {args.qa.name} absent from the chunk corpus:")
        for sf in sorted(unknown):
            print(f"  {sf}")
        print("  -> those rows fall back to their oracle chunk alone.")

    records = [
        build_pool(row, chunks, chunk_vecs, q_vecs[i], args.top_k)
        for i, (_, row) in enumerate(tqdm(list(qa.iterrows()), desc="pooling"))
    ]

    out = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"Wrote {len(out)} pools to {args.out} "
        f"(mean {out.n_pool_chunks.mean():.1f} chunks, mean {out.pool_context.str.len().mean():.0f} chars)"
    )


if __name__ == "__main__":
    main()
