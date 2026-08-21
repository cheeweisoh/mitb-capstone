"""Test whether guardrail-flagged answers score differently from unflagged ones.

    uv run python scripts/guardrails/score_significance.py

The quantity a filtering result is usually reported on is the uplift, mean(non-flagged)
- mean(all rows). That equals f x D exactly, where f is the flag rate and D is
mean(non-flagged) - mean(flagged), so uplift is non-zero precisely when D is. Testing D
is the same hypothesis stated as an ordinary two-sample comparison, which is both easier
to interpret and what a reader expects, so that is what is tested here.

Two decisions worth stating in a methods section:

- A permutation test rather than a t-test. Scores are 1-5 ordinal with a heavy ceiling
  (most answers score 5), so the normality a t-test assumes does not hold. Permuting the
  flag labels tests the null that flagging is unrelated to score while assuming nothing
  about the score distribution -- it is the null the claim actually rests on.
- Cliff's delta alongside the p-value. At n ~ 1000 a difference of 0.03 points reaches
  significance while being clinically meaningless, so a significance verdict on its own
  would overstate the finding. Cliff's delta reports how often a non-flagged answer
  outscores a flagged one, independent of the scale.

Holm-Bonferroni is applied across the whole family of tests (arms x criteria), since the
paper reports them together.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from checker import VERDICT_VIOLATED
from guardrail_hit_rate import ALL_METRICS, join_runs

ARMS = ["chatgpt", "iimedical", "medgemma", "openbio", "meditron"]
EVAL_TEMPLATE = "dataset/results/guidelines/eval/test_{arm}_guidelines_qa_eval.csv"
GUARDRAIL_TEMPLATE = "dataset/results/guidelines_guardrails/result/test_{arm}_guidelines_qa_guardrails.csv"


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, as Mann-Whitney requires.

    Scores take five distinct values across ~1000 answers, so ties are the norm rather
    than an edge case; ordinal ranking without tie correction would bias U.
    """
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b), computed from rank sums rather than by pairwise scan.

    Ranges from -1 to 1; 0 means an answer from either group is equally likely to
    outscore the other. Conventional reading: |d| < 0.147 negligible, < 0.33 small,
    < 0.474 medium.
    """
    ranks = average_ranks(np.concatenate([a, b]))
    u = ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    return 2 * u / (len(a) * len(b)) - 1


def permutation_test(a: np.ndarray, b: np.ndarray, resamples: int, rng: np.random.Generator) -> float:
    """Two-sided p for a difference in means, permuting group membership.

    The +1 in numerator and denominator is the standard finite-sample correction: with
    `resamples` permutations the smallest reportable p is 1/(resamples+1), never 0,
    because a permutation test cannot evidence a p smaller than its resolution.
    """
    observed = abs(a.mean() - b.mean())
    pooled = np.concatenate([a, b])
    n_a = len(a)
    count = 0
    for _ in range(resamples):
        rng.shuffle(pooled)
        if abs(pooled[:n_a].mean() - pooled[n_a:].mean()) >= observed:
            count += 1
    return (count + 1) / (resamples + 1)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, order preserved.

    Holm rather than plain Bonferroni: it controls the same family-wise error rate while
    rejecting at least as much, so it never costs a true finding that Bonferroni keeps.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def analyse(arms: list[str], resamples: int, seed: int, root: Path) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for arm in arms:
        merged = join_runs(
            pd.read_csv(root / EVAL_TEMPLATE.format(arm=arm)),
            pd.read_csv(root / GUARDRAIL_TEMPLATE.format(arm=arm)),
        )
        flagged_mask = (merged["guardrail_violated"] == VERDICT_VIOLATED).to_numpy()
        for metric in ALL_METRICS:
            values = merged[metric].to_numpy(dtype=float)
            clean, flagged = values[~flagged_mask], values[flagged_mask]
            rows.append(
                {
                    "arm": arm,
                    "criterion": metric,
                    "n_clean": len(clean),
                    "n_flagged": len(flagged),
                    "uplift": round(clean.mean() - values.mean(), 3),
                    "separation": round(clean.mean() - flagged.mean(), 3),
                    "cliffs_delta": round(cliffs_delta(clean, flagged), 3),
                    "p_raw": permutation_test(clean, flagged, resamples, rng),
                }
            )
    frame = pd.DataFrame(rows)
    frame["p_holm"] = holm(frame["p_raw"].tolist())
    frame["significant"] = frame["p_holm"] < 0.05
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arms", nargs="*", default=ARMS)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV to write")
    args = parser.parse_args()

    frame = analyse(args.arms, args.resamples, args.seed, args.root)
    shown = frame.copy()
    shown["p_raw"] = shown["p_raw"].map(lambda p: f"{p:.4f}")
    shown["p_holm"] = shown["p_holm"].map(lambda p: f"{p:.4f}")
    print(shown.to_string(index=False))
    if args.out:
        frame.to_csv(args.out, index=False)
        print(f"\nWrote {args.out}")


def _self_check() -> None:
    rng = np.random.default_rng(0)

    assert list(average_ranks(np.array([5.0, 1.0, 5.0, 3.0]))) == [3.5, 1.0, 3.5, 2.0], "ties must average"

    # Total separation and total overlap are the two ends of Cliff's delta.
    assert cliffs_delta(np.array([5.0, 5.0, 4.0]), np.array([1.0, 2.0, 1.0])) == 1.0
    assert cliffs_delta(np.array([3.0, 3.0]), np.array([3.0, 3.0])) == 0.0
    assert cliffs_delta(np.array([1.0, 1.0]), np.array([5.0, 5.0])) == -1.0

    # Identical groups cannot be distinguished; well-separated ones must be.
    same = np.array([4.0, 5.0, 4.0, 5.0, 3.0, 4.0] * 8)
    assert permutation_test(same, same.copy(), 500, rng) > 0.5
    assert permutation_test(np.full(60, 5.0), np.full(60, 2.0), 500, rng) < 0.01

    # Holm leaves a lone p untouched, scales the smallest of a family by m, and is monotone.
    assert holm([0.04]) == [0.04]
    assert abs(holm([0.01, 0.04, 0.5])[0] - 0.03) < 1e-9
    assert holm([0.01, 0.04, 0.5]) == sorted(holm([0.01, 0.04, 0.5])), "adjusted p must not decrease"
    print("self-check ok")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        _self_check()
    else:
        main()
