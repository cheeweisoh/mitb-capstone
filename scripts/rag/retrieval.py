from typing import Callable

import pandas as pd
import torch
from sentence_transformers import CrossEncoder
from tqdm.auto import tqdm

from config import DEVICE, MIN_SCORE, TOP_K
from indexing import embed_model, search_embedding
from llms import Truncated, hyde_llm


def embed_queries(queries: list[str]) -> list[list[float]]:
    return embed_model.get_text_embedding_batch(queries, show_progress=False)

def retrieve(query: str, top_k: int = TOP_K, min_score: float = MIN_SCORE,
             query_transform: Callable[[str], str] | None = None) -> pd.DataFrame:
    """One query in, ranked chunks out. query_transform is the HyDE hook (step 2):
    it changes what gets EMBEDDED, never what the generator/verifier later sees."""
    embedded = query_transform(query) if query_transform else query
    hits = search_embedding(embed_queries([embedded])[0], top_k, min_score)
    return hits.assign(query=query, embedded_query=embedded)

def retrieve_many(qa: pd.DataFrame, question_col: str = "question",
                  top_k: int = TOP_K, min_score: float = MIN_SCORE,
                  query_transform: Callable[[str], str] | None = None) -> pd.DataFrame:
    """Long format: one row per (qa_id, retrieved chunk). qa_id is the qa frame's
    index -- carry it (and the question text) so nothing downstream ever joins
    on row position."""
    questions = qa[question_col].tolist()
    embedded = [query_transform(x) for x in tqdm(questions, desc="transform")] if query_transform else questions
    embs = embed_queries(embedded)

    out = []
    for (qa_id, _), question, emb_q, emb in tqdm(
            list(zip(qa.iterrows(), questions, embedded, embs)), desc="retrieve"):
        hits = search_embedding(emb, top_k, min_score)
        hits.insert(0, "qa_id", qa_id)
        out.append(hits.assign(query=question, embedded_query=emb_q))

    df = pd.concat(out, ignore_index=True)
    first = ["qa_id", "query", "rank", "source_file", "heading", "score"]
    return df[first + [c for c in df.columns if c not in first]]


HYDE_SYSTEM = (
    "You write short, factual passages in the style of a clinical practice guideline. "
    "Return the passage only."
)

HYDE_USER = """\
Write a short passage (2-4 sentences), in the style of a clinical practice guideline, that would \
directly answer this patient's question. Use formal clinical/guideline language and terminology, \
not patient-facing language -- this passage is only used to help find the right guideline excerpt, \
it is never shown to the patient.

Patient question:
{question}\
"""

HYDE_CACHE: dict[str, str] = {}
HYDE_FALLBACKS: list[str] = []

def hyde_passage(question: str, llm: Callable[[str, str], str] = hyde_llm) -> str:
    if question not in HYDE_CACHE:
        try:
            passage = llm(HYDE_SYSTEM, HYDE_USER.format(question=question))
        except Truncated as e:
            passage = ""
        if not passage:
            HYDE_FALLBACKS.append(question)
        HYDE_CACHE[question] = passage or question
    return HYDE_CACHE[question]

def retrieve_hyde_only(question: str, fetch_k: int = 20, llm: Callable[[str, str], str] = hyde_llm) -> pd.DataFrame:
    passage = hyde_passage(question, llm)
    hits = search_embedding(embed_queries([passage])[0], fetch_k, min_score=0.0).rename(
        columns={"score": "hyde_score", "rank": "hyde_rank"})
    return hits.assign(raw_score=pd.NA, raw_rank=pd.NA, found_by="hyde",
                        score=hits.hyde_score, query=question,
                        hyde_passage=passage).reset_index(drop=True)

def retrieve_dual(question: str, fetch_k: int = 20, llm: Callable[[str, str], str] = hyde_llm) -> pd.DataFrame:
    passage = hyde_passage(question, llm)
    e_raw, e_hyde = embed_queries([question, passage])

    raw  = search_embedding(e_raw,  fetch_k, min_score=0.0).rename(
        columns={"score": "raw_score", "rank": "raw_rank"})
    hyde = search_embedding(e_hyde, fetch_k, min_score=0.0).rename(
        columns={"score": "hyde_score", "rank": "hyde_rank"})

    keys = ["chunk_id", "source_file", "start_page", "end_page", "heading", "word_count", "text"]
    m = raw.merge(hyde, on=keys, how="outer")
    m["found_by"] = m.apply(
        lambda r: "both" if pd.notna(r.raw_score) and pd.notna(r.hyde_score)
        else ("raw" if pd.notna(r.raw_score) else "hyde"), axis=1)
    m["score"] = m[["raw_score", "hyde_score"]].max(axis=1)
    return m.assign(query=question, hyde_passage=passage).reset_index(drop=True)

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
reranker = CrossEncoder(RERANK_MODEL, max_length=512, device=DEVICE)

def rerank(question: str, candidates: pd.DataFrame, top_k: int = TOP_K,
           min_score: float | None = MIN_SCORE) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    pairs = [(question, t) for t in candidates.text]
    scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()   # MPS allocator otherwise grows a high-water mark across a sweep

    out = (candidates.assign(rerank_score=[float(s) for s in scores])
                     .sort_values("rerank_score", ascending=False, kind="stable")
                     .head(top_k))
    if min_score is not None:
        out = out[out.score >= min_score]
    return out.assign(rank=range(1, len(out) + 1)).reset_index(drop=True)

def retrieve_hyde_rerank(question: str, top_k: int = TOP_K, fetch_k: int = 20,
                         min_score: float | None = MIN_SCORE,
                         llm: Callable[[str, str], str] = hyde_llm) -> pd.DataFrame:
    return rerank(question, retrieve_dual(question, fetch_k, llm), top_k, min_score)

def retrieve_many_hyde_rerank(qa: pd.DataFrame, question_col: str = "question",
                              top_k: int = TOP_K, fetch_k: int = 20,
                              min_score: float | None = MIN_SCORE,
                              llm: Callable[[str, str], str] = hyde_llm,
                              keep_pool: bool = False) -> pd.DataFrame:
    rows, pools = [], []
    for qa_id, row in tqdm(list(qa.iterrows()), desc="hyde+rerank"):
        question = row[question_col]
        cand = retrieve_dual(question, fetch_k, llm)
        if keep_pool:
            pools.append(cand.assign(qa_id=qa_id, stage="pool",
                                     rank=cand.score.rank(ascending=False, method="first")))
        hits = rerank(question, cand, top_k, min_score)
        rows.append(hits.assign(qa_id=qa_id, stage="reranked"))

    first = ["qa_id", "stage", "query", "rank", "source_file", "heading", "rerank_score", "score", "found_by"]
    df = pd.concat(rows + pools, ignore_index=True)
    return df[[c for c in first if c in df] + [c for c in df.columns if c not in first]]
