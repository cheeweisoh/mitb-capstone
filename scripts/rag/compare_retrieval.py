"""plain vs hyde retrieval, per generator. Run after the four cmp100 arms are evaluated.

Joins on `question`, never row position: answer_many appends in completion order
and skips rows it gave up on, so two arms' CSVs are not row-aligned even when
they came from the same 100-question sample.
"""
import sys
from pathlib import Path

import pandas as pd

SCORES = ["clinical_correctness", "guideline_adherence", "safety", "escalation_alignment"]
DATASET = Path(__file__).resolve().parents[2] / "dataset"
VARIANTS = ("plain", "hyde")


def retrieval_diff() -> None:
    """What the two retrievers actually hand the generator, before any drafting.

    Reads the gate caches straight off disk rather than importing pipeline --
    that import builds an OpenAI client and loads the cross-encoder, neither of
    which an offline analysis needs.
    """
    caches = {}
    for v in VARIANTS:
        df = pd.read_csv(DATASET / f"rag/gated_chunks{'' if v == 'plain' else '_' + v}.csv")
        caches[v] = {q: set(g.chunk_id.dropna()) for q, g in df.groupby("question", sort=False)}
    shared = set(caches["plain"]) & set(caches["hyde"])
    rows = []
    for q in shared:
        a, b = caches["plain"][q], caches["hyde"][q]
        rows.append({"n_plain": len(a), "n_hyde": len(b), "overlap": len(a & b),
                     "hyde_only": len(b - a), "empty_plain": not a, "empty_hyde": not b})
    d = pd.DataFrame(rows)
    print(f"\n== post-gate retrieval, n={len(d)} questions in both caches ==")
    print(d[["n_plain", "n_hyde", "overlap", "hyde_only"]].mean().round(2))
    identical = (d.overlap == d.n_plain) & (d.overlap == d.n_hyde)
    print(f"identical chunk sets: {identical.sum()}/{len(d)}")
    print(f"nothing survived the gate -- plain: {d.empty_plain.sum()}, hyde: {d.empty_hyde.sum()}")


def load(model: str, variant: str) -> pd.DataFrame:
    df = pd.read_csv(DATASET / f"rag/cmp100_{model}_{variant}_eval.csv")[["question", *SCORES]]
    return df.assign(model=model, retrieval=variant)


if __name__ == "__main__":
    models = sys.argv[1:] or ["chatgpt", "medgemma"]
    retrieval_diff()

    arms = pd.concat([load(m, v) for m in models for v in VARIANTS], ignore_index=True)
    print("\n== means ==")
    print(arms.groupby(["model", "retrieval"])[SCORES].mean().round(2))

    for model in models:
        paired = arms[arms.model == model].pivot(
            index="question", columns="retrieval", values=SCORES).dropna()
        delta = pd.DataFrame({s: paired[(s, "hyde")] - paired[(s, "plain")] for s in SCORES})
        print(f"\n== {model}: hyde - plain, n={len(delta)} paired questions ==")
        print(pd.DataFrame({"mean_delta": delta.mean().round(3),
                            "hyde_better": (delta > 0).sum(),
                            "plain_better": (delta < 0).sum(),
                            "tied": (delta == 0).sum()}))
