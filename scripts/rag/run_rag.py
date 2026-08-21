import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))

from config import DATASET, ENV_PATH, MAX_CONTEXT_CHARS, QA_PATH

# Before importing anything that builds an API client at module scope: llms.py
# constructs OpenAI() on import, which raises without OPENAI_API_KEY on the env.
load_dotenv(ENV_PATH)

from indexing import get_index, load_nodes
from llms import MODELS, chatgpt, load_llm
from pipeline import (GATE_CACHE_PATH, GATE_FAILURES, answer_many, answer_many_batched,
                      build_gate_cache, cached_retrieve, loop_summary)
from retrieval import retrieve, retrieve_hyde_rerank

# "plain" is what every arm ran before this flag existed: one dense search on the
# raw question. "hyde" is the paper's described pipeline -- raw + HyDE passage,
# 20 candidates each, cross-encoder over the union, top_k out.
RETRIEVERS = {"plain": retrieve, "hyde": retrieve_hyde_rerank}


def draft_limits(name: str) -> tuple[int, int]:
    """(max_tokens, max_context_chars) for one arm. Both default to the values every
    arm used before meditron needed its own -- see MODELS for why it does."""
    cfg = MODELS.get(name, {})
    return cfg.get("max_tokens", 768), cfg.get("max_context_chars", MAX_CONTEXT_CHARS)


def make_draft_llm(name: str):
    """chatgpt goes through the API seam; everything else is a local HFChat.
    truncate_ok is what the open models need -- a draft has no handler above it to
    catch Truncated, so it trims the dangling sentence instead."""
    if name == "chatgpt":
        return partial(chatgpt, max_tokens=512)
    return partial(load_llm(name), max_tokens=draft_limits(name)[0], truncate_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one RAG arm over the QA sample.")
    ap.add_argument("--model", default="medgemma", choices=["chatgpt", *MODELS])
    ap.add_argument("--qa", type=Path, default=QA_PATH,
                    help=f"QA CSV, needs a 'question' column (default: {QA_PATH.name})")
    ap.add_argument("--sample", type=int,
                    help="draw N questions at seed 42 so every arm sees the same set; "
                         "omit to run the whole file")
    ap.add_argument("--rows", type=int, help="limit to the first N of that sample (smoke runs)")
    ap.add_argument("--retrieval", default="plain", choices=list(RETRIEVERS))
    ap.add_argument("--batch", type=int, metavar="N",
                    help="draft N rows in one forward pass (local HF models only). Start at 4 "
                         "and raise until it OOMs -- a 10k-char context is ~2.5k tokens of KV per row.")
    ap.add_argument("--out", type=Path, help="default: dataset/rag/<model>_arm_with_gate[_<qa>].csv")
    args = ap.parse_args()

    # Keep the bare name for the default corpus so existing arm files still resume,
    # but tag anything else -- answer_many appends, so two datasets sharing one path
    # would silently interleave into a single unusable arm.
    tag = "" if args.qa == QA_PATH else f"_{args.qa.stem}"
    rtag = "" if args.retrieval == "plain" else f"_{args.retrieval}"
    out_path = args.out or DATASET / f"rag/{args.model}_arm_with_gate{tag}{rtag}.csv"
    # The gate cache is keyed by question alone, so the two retrievers MUST NOT
    # share a file: the second arm would hit on every question and silently reuse
    # the first arm's chunks, comparing two identical retrievals.
    retrieve_fn = RETRIEVERS[args.retrieval]
    cache_path = GATE_CACHE_PATH.with_stem(GATE_CACHE_PATH.stem + rtag)

    qa_df = pd.read_csv(args.qa)
    if "question" not in qa_df.columns:
        raise SystemExit(f"{args.qa} has no 'question' column: {list(qa_df.columns)}")
    qa_sample = qa_df if not args.sample else qa_df.sample(n=min(args.sample, len(qa_df)), random_state=42)
    if args.rows:
        qa_sample = qa_sample.head(args.rows)

    nodes = load_nodes()
    index = get_index(nodes)
    assert index.vector_store._faiss_index.ntotal == len(nodes), "index/CSV describe different corpora"

    gate_cache = build_gate_cache(qa_sample, retrieve_fn=retrieve_fn, path=cache_path)
    assert not GATE_FAILURES, f"{len(GATE_FAILURES)} gate failures -- cache is partly ungated"

    print(f"arm={args.model} retrieval={args.retrieval} qa={args.qa.name} "
          f"rows={len(qa_sample)} -> {out_path}")
    # Deliberate double gate, not an oversight: cached_retrieve serves post-gate chunks,
    # then answer_question gates again. The second pass re-judges with fresh C1..Cn labels
    # over the reduced set and drops ~10% more on wide entries, it gates chunks a redraft
    # requery pulls in fresh (which the cache never saw), and it is what populates
    # gate_reasoning. Costs roughly one extra gpt-4o-mini call per row per iteration.
    max_tokens, ctx_chars = draft_limits(args.model)
    if args.batch:
        if args.model == "chatgpt":
            raise SystemExit("--batch drives HFChat.batch(); chatgpt has no batch seam")
        out = answer_many_batched(qa_sample, out_path, cache=gate_cache,
                                  batch_size=args.batch, llm=load_llm(args.model),
                                  max_tokens=max_tokens, max_context_chars=ctx_chars,
                                  retrieve_fn=retrieve_fn)
    else:
        out = answer_many(qa_sample, out_path,
                          retrieve_fn=partial(cached_retrieve, cache=gate_cache,
                                              retrieve_fn=retrieve_fn),
                          max_context_chars=ctx_chars,
                          llm=make_draft_llm(args.model))
    print(loop_summary(out))
