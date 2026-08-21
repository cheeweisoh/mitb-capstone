from pathlib import Path

import pandas as pd

from config import DATASET

ARM_PATHS = [
    DATASET / "rag/chatgpt_arm_no_rag_eval.csv",
    DATASET / "rag/chatgpt_arm_with_gate_eval.csv",
    DATASET / "rag/chatgpt_arm_with_gate_gateprompt2_eval.csv",
    DATASET / "rag/chatgpt_arm_with_gate_loopprompts3_eval.csv",
    DATASET / "rag/chatgpt_arm_with_gate_hydererank4_eval.csv",
]

criteria = ["clinical_correctness", "guideline_adherence", "safety", "escalation_alignment"]
ARM_COLS = criteria + [f"{x}_reasoning" for x in criteria] + ["generated_answer"]


def load_arms(paths, key: str = "question", shared: tuple = ("answer",)):
    arms, merged = [], None
    for p in paths:
        arm = Path(p).stem.removeprefix("chatgpt_arm_").removesuffix("_eval")
        df = pd.read_csv(p)
        varying = [x for x in ARM_COLS if x in df]
        cols = [key, *varying, *([x for x in shared if x in df] if merged is None else [])]
        df = df[cols].rename(columns={x: f"{x}_{arm}" for x in varying})
        if merged is None:
            merged, n0 = df, len(df)
        else:
            merged = merged.merge(df, on=key)
        arms.append(arm)
        if len(merged) != n0:
            print(f"  ! {arm}: inner join dropped {n0 - len(merged)} rows")
    return merged, arms


def summary(merged, arms, criteria=criteria):
    return pd.DataFrame({a: [merged[f"{c}_{a}"].mean() for c in criteria] for a in arms},
                        index=criteria).round(2)


def biggest_drops(merged: pd.DataFrame, k: int = 10, criterion: str | None = None,
                criteria: list[str] = criteria, a: str = "no_rag", b: str = "with_gate_loopprompts3",
                sources: pd.DataFrame | None = None, extra: list[str] = ()) -> pd.DataFrame:
    cols = [criterion] if criterion else criteria
    delta = pd.DataFrame({c: merged[f"{c}_{b}"] - merged[f"{c}_{a}"] for c in cols})

    gold = "answer" if "answer" in merged else f"answer_{a}"
    verdict = [f"{c}{sfx}_{arm}" for c in cols for sfx in ("", "_reasoning") for arm in (a, b)]
    text = [c for c in (gold, f"generated_answer_{a}", f"generated_answer_{b}", *verdict, *extra)
            if c in merged]

    out = (merged[["question", *text]]
            .join(delta.add_prefix("Δ"))
            .assign(Δtotal=delta.sum(axis=1))
            .nsmallest(k, "Δtotal"))

    if sources is not None:
        prov = [c for c in sources.columns if c != "question" and c not in out]
        out = out.merge(sources[["question", *prov]].drop_duplicates("question"),
                        on="question", how="left")
        out = out[[*prov, *out.columns.drop(prov)]]
    return out.reset_index(drop=True)


def show_drop(row: pd.Series, criteria: list[str] = criteria,
            a: str = "no_rag", b: str = "with_gate_loopprompts3") -> None:
    deltas = "  ".join(f"{c}:{row['Δ' + c]:+.0f}" for c in criteria if f"Δ{c}" in row)
    print(f"Δtotal {row['Δtotal']:+.0f}  |  {deltas}")
    print(f"{row.get('source_file', '?')} p{row.get('page_num', '?')}  kind={row.get('final_kind', '-')}\n")
    for label in ("question", "chunk", "answer_no_rag", "generated_answer_no_rag",
                "generated_answer_with_gate_loopprompts3", "gate_reasoning"):
        if label in row and pd.notna(row[label]):
            print(f"--- {label} ---\n{row[label]}\n")

    for c in criteria:
        if f"Δ{c}" not in row:
            continue
        sa, sb = row.get(f"{c}_{a}"), row.get(f"{c}_{b}")
        span = f"{sa:.0f} → {sb:.0f}" if pd.notna(sa) and pd.notna(sb) else "?"
        print(f"--- {c}  {span}  ({row['Δ' + c]:+.0f}) ---")
        for arm in (a, b):
            why = row.get(f"{c}_reasoning_{arm}")
            if pd.notna(why):
                print(f"  [{arm}] {why}")
        print()
