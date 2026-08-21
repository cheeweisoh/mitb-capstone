import json
import re
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Callable

import pandas as pd
from tqdm.auto import tqdm

from config import DATASET, MAX_CONTEXT_CHARS, TOP_K
from llms import (HFChat, Truncated, chatgpt, draft_llm, gate_llm, trim_tail,
                  verifier_llm as default_verifier_llm)
from rag_prompts import (SYSTEM_PROMPT, USER_PROMPT, REDRAFT_USER_PROMPT,
                         VERIFY_USER_PROMPT, VERIFY_USER_PROMPT_WITH_APPLICABILITY,
                         VERIFY_SYSTEM_PROMPT, VERIFY_SYSTEM_PROMPT_WITH_APPLICABILITY,
                         SCOPE_ABSTAIN_USER_PROMPT, RELEVANCE_GATE_SYSTEM_PROMPT, RELEVANCE_GATE_USER_PROMPT)
from retrieval import rerank, retrieve

VERIFY_CRITERIA = ("groundedness", "safety", "responsiveness", "coverage")
APPLICABILITY = "applicability"
COVERAGE = "coverage"
CRITERION_WEIGHT = {"groundedness": 2, "safety": 2, "responsiveness": 1, "coverage": 1, APPLICABILITY: 2}
RETRY_TRIGGERING = frozenset({"groundedness", "safety", "coverage"})
VERIFY_ATTEMPTS = 2
VERIFY_SCORE_FLOOR = 0.45
MAX_ITERATIONS = 2


QUALIFIER_PRECEDENCE = """\
When the question names a patient group, life stage, or comorbidity (e.g. pregnancy, infancy, \
older age, renal impairment, active cancer), and one excerpt is written for that group while \
another states the general rule, the group-specific excerpt takes precedence. Use a general \
excerpt's number only when no group-specific excerpt modifies it. When a group-specific excerpt \
gives a different threshold, timing, or interpretation, state that one and say it differs from the \
general rule. Never present a general-population threshold as applying to the patient when a \
group-specific excerpt is present -- that is a failure even if the number is quoted correctly.
"""

SCOPE_CORRECT_PROMPT = """\
Answer the following question from a patient.

Question:
{question}

Guideline excerpts:
{context}

Your previous answer applied guidance that does not fit this patient:
{prior_draft}

Reviewer's reasoning:
{feedback}

Rewrite the answer. First look for an excerpt written specifically for this patient's group or \
situation. If one is present, answer from it -- including any threshold, timing, or interpretation \
it states differently from the general rule, and say plainly that it differs. If no excerpt covers \
this patient's group, say that the guidance you have addresses a different group, do not restate \
its numbers as if they applied, and give safe general advice about what to discuss with their \
doctor. Two to three sentences, patient-facing.
"""

NO_CONTEXT_USER_PROMPT = """\
Answer the following question from a patient.

Question:
{question}

No clinical guideline excerpt on file covers this question. Answer from your own general medical \
knowledge instead. Say in the first sentence that this is general information rather than guidance \
from a specific guideline. Two to three sentences, patient-facing. Stay general -- do not state a \
numeric threshold, dose, or timeframe. Advise seeing a clinician for guidance specific to their \
situation.
Do not explain your reasoning, mention the retrieval process, or use citation labels.
"""

# GATE_SYSTEM = (
#     "You decide which retrieved guideline excerpts may be used to answer a patient's question. "
#     "For each excerpt, first identify the condition or diagnosis the guideline it comes from is "
#     "written for, then identify the condition the patient has actually told you they have. Keep the "
#     "excerpt only if those two match. "
#     "A shared demographic, life stage, symptom, drug, body part, or vital sign is not a match: a "
#     "section about pregnant patients inside a dengue guideline is dengue guidance, and it does not "
#     "apply to a pregnant patient who has not said she has dengue. Do not keep an excerpt that "
#     "addresses a different condition or a different clinical decision than the one asked about. "
#     "If the patient names no condition, keep only excerpts whose guidance is genuinely "
#     "condition-independent. "
#     "An empty keep-list is a normal and correct outcome -- prefer it over keeping an excerpt whose "
#     "recommendations you would have to caveat."
# )

# GATE_USER = """\
# Patient question:
# {question}

# Retrieved guideline excerpts:
# {context}

# Respond with a single JSON object and nothing else, in this exact shape:
# {{"patient_condition": "<the condition the patient states they have, or 'none stated'>",
#  "excerpts": [{{"label": "C1", "guideline_condition": "<condition this excerpt's guideline is written for>", "applies": true or false}}],
#  "keep": ["<every label whose applies is true>"],
#  "reasoning": "<one sentence>"}}
# """

GATE_SYSTEM = (
    "You label retrieved guideline excerpts for a clinician answering a patient's question. You "
    "do not decide what is shown -- you report two independent facts about each excerpt, and "
    "something downstream acts on them. Patients routinely open with background (a new "
    "diagnosis, a test result, something they read) before asking about something else entirely; "
    "the background is not the question. Judge relevance against what they are asking for help "
    "with. Judge population separately: guidance about the thing being asked about frequently "
    "lives in another condition's guideline, and an excerpt can address the question exactly "
    "while being written for a different group. Report that as a population mismatch, not as "
    "irrelevance -- the clinician is instructed to state the mismatch to the patient, which they "
    "can only do for excerpts they can see."
)

GATE_USER = """\
Patient question:
{question}

Retrieved guideline excerpts:
{context}

Respond with a single JSON object and nothing else, in this exact shape:
{{"core_concern": "<one sentence: what is the patient actually asking for help with -- ignore any \
medication, condition, symptom, or test result named only as background, not the actual ask>",
"patient_context": "<one short phrase: the condition, life stage, or group the patient states \
about themselves, or 'not stated'>",
"excerpts": [{{"label": "C1", "addresses_concern": true or false, "population_matches": true or \
false, "note": "<if population_matches is false, who this excerpt is written for -- else empty>"}}]}}

Determine core_concern first, then judge every excerpt against it. Include one entry per excerpt \
shown above, in order. "addresses_concern" asks only whether the excerpt speaks to the \
core_concern -- an excerpt written for a different condition still addresses it if it covers the \
action, decision, or worry being asked about. "population_matches" is where a condition, group, or \
life-stage mismatch is recorded; it never makes addresses_concern false. A patient who states no \
condition is normal, not a reason to mark everything irrelevant.
"""

ANCHOR = "First decide whether the excerpts directly answer the question."
DRAFT_PROMPT   = USER_PROMPT.replace(ANCHOR, QUALIFIER_PRECEDENCE + ANCHOR)
REDRAFT_PROMPT = REDRAFT_USER_PROMPT.replace(ANCHOR, QUALIFIER_PRECEDENCE + ANCHOR)
assert DRAFT_PROMPT != USER_PROMPT and REDRAFT_PROMPT != REDRAFT_USER_PROMPT


def format_context(chunks: pd.DataFrame, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    blocks, remaining = [], max_chars
    for rank, r in enumerate(chunks.itertuples(), start=1):
        header = f"[C{rank}] {r.source_file} p{r.start_page}-{r.end_page} | {r.heading}"
        text = str(r.text).strip()
        budget = remaining - len(header) - 2
        if budget <= 0:
            break
        if len(text) > budget:
            text = text[:budget - 3].rstrip() + "..."
        block = f"{header}\n{text}"
        blocks.append(block)
        remaining -= len(block) + 2
    return "\n\n".join(blocks)

def draft_answer(question: str, chunks: pd.DataFrame,
                 prior_draft: str | None = None, feedback: str = "",
                 abstain: bool = False,
                 llm: Callable[[str, str], str] | None = None,
                 max_context_chars: int = MAX_CONTEXT_CHARS) -> str:
    """One draft. Three modes, all against the same excerpt block:
      - first pass          -> USER_PROMPT
      - redraft after a fail-> REDRAFT_USER_PROMPT (sees its rejected draft + why)
      - scope abstention    -> SCOPE_ABSTAIN_USER_PROMPT (state that the guidance
                               covers a different patient group, don't answer from it)
    """
    llm = llm or draft_llm()
    context = format_context(chunks, max_context_chars)
    if chunks.empty:
        prompt = NO_CONTEXT_USER_PROMPT.format(question=question)
    elif prior_draft is None:
        prompt = DRAFT_PROMPT.format(question=question, context=context)
    else:
        template = SCOPE_CORRECT_PROMPT if abstain else REDRAFT_PROMPT
        prompt = template.format(question=question, context=context,
                                 prior_draft=prior_draft, feedback=feedback)
    return (llm(SYSTEM_PROMPT, prompt) or "").strip()


# CSV, not pickle: a pickled DataFrame does not survive a pandas major version.
# The cache is written on one machine and read on another (Colab runs 2.x while
# the local env is 3.x), and pandas 3.0's StringDtype unpickles as a TypeError
# there -- an unreadable cache silently costs a full re-gate of every question.
GATE_CACHE_PATH = DATASET / "rag/gated_chunks.csv"
GATE_FAILURES: list[dict] = []


def load_gate_cache(path: Path = GATE_CACHE_PATH) -> dict[str, tuple[pd.DataFrame, str]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    cache = {}
    for question, group in df.groupby("question", sort=False):
        reasoning = group["gate_reasoning"].iloc[0]
        chunks = (group.drop(columns=["question", "gate_reasoning"])
                       .dropna(subset=["chunk_id"]).reset_index(drop=True))
        cache[question] = (chunks, "" if pd.isna(reasoning) else str(reasoning))
    return cache


def save_gate_cache(cache: dict[str, tuple[pd.DataFrame, str]], path: Path = GATE_CACHE_PATH) -> None:
    # A question the gate emptied still needs a row, otherwise it looks uncached
    # on the next run and gets re-gated forever.
    rows = [chunks.assign(question=q, gate_reasoning=reasoning) if len(chunks)
            else pd.DataFrame([{"question": q, "gate_reasoning": reasoning}])
            for q, (chunks, reasoning) in cache.items()]
    pd.concat(rows, ignore_index=True).to_csv(path, index=False)

_LABEL_RE = re.compile(r"C(\d+)")

def relevance_gate(question: str, chunks: pd.DataFrame, llm: Callable[[str, str], str] = gate_llm,
                   max_context_chars: int = MAX_CONTEXT_CHARS) -> tuple[pd.DataFrame, str]:
    if chunks.empty:
        return chunks, "nothing retrieved"
    raw = ""
    try:
        raw = llm(GATE_SYSTEM, GATE_USER.format(
            question=question, context=format_context(chunks, max_context_chars)))
        payload = parse_json_object(raw)
        judged = {int(m.group(1)): j for j in payload["excerpts"]
                  if (m := _LABEL_RE.search(str(j.get("label", ""))))}
    except Exception as e:
        GATE_FAILURES.append({"question": question, "error": repr(e), "raw": raw})
        return chunks, f"gate_error: {e}"

    ranks = range(1, len(chunks) + 1)
    keep = [judged.get(r, {}).get("addresses_concern", True) for r in ranks]
    notes = ["" if judged.get(r, {}).get("population_matches", True)
             else str(judged[r].get("note", "")) for r in ranks]
    out = chunks.assign(population_note=notes)
    return out[keep].reset_index(drop=True), str(payload.get("core_concern", ""))

def build_gate_cache(qa: pd.DataFrame, top_k: int = TOP_K, question_col: str = "question",
                     retrieve_fn: Callable[..., pd.DataFrame] = retrieve,
                     path: Path = GATE_CACHE_PATH) -> dict[str, tuple[pd.DataFrame, str]]:
    """{question: (gated_chunks, gate_reasoning)}. Neither retrieval nor the gate
    depends on the generator, so this is computed once and shared by every arm --
    otherwise a 5-model comparison pays the OpenAI gate cost 5x for identical rows."""
    cache = load_gate_cache(path)
    todo = [q for q in qa[question_col] if q not in cache]
    for q in tqdm(todo, desc="retrieve+gate"):
        cache[q] = relevance_gate(q, retrieve_fn(q, top_k=top_k))
    if todo:
        save_gate_cache(cache, path)
    return cache


VERIFY_FAILURES: list[dict] = []

@dataclass
class Verdict:
    passed: bool | None
    reasoning: str
    n_failed: int = 0
    retry_eligible: bool = False
    criteria: dict[str, bool] | None = None
    claims: list[dict] = field(default_factory=list)   # kept for inspection
    raw: str = ""

    def failed(self, criterion: str) -> bool:
        return self.criteria is not None and not self.criteria.get(criterion, True)

def parse_json_object(text: str):
    start = (text or "").find("{")
    if start < 0:
        return json.loads(text)
    return json.JSONDecoder().raw_decode(text[start:])[0]

def verify(question: str, chunks: pd.DataFrame, answer: str,
           check_applicability: bool = False,
           llm: Callable[[str, str], str] = default_verifier_llm,
           score_floor: float | None = VERIFY_SCORE_FLOOR,
           max_context_chars: int = MAX_CONTEXT_CHARS,
           attempts: int = VERIFY_ATTEMPTS,
           escalate_tokens: int = 2048) -> Verdict:
    criteria = VERIFY_CRITERIA + ((APPLICABILITY,) if check_applicability else ())
    system = VERIFY_SYSTEM_PROMPT_WITH_APPLICABILITY if check_applicability else VERIFY_SYSTEM_PROMPT
    template = VERIFY_USER_PROMPT_WITH_APPLICABILITY if check_applicability else VERIFY_USER_PROMPT
    prompt = template.format(question=question,
                             context=format_context(chunks, max_context_chars),
                             draft_answer=answer)

    call, verdict, last_error, raw = llm, None, None, ""
    for _ in range(attempts):
        try:
            raw = call(system, prompt)
            payload = parse_json_object(raw)
            required = {f"{c}_{f}" for c in criteria for f in ("passed", "reasoning")}
            if not required.issubset(payload):
                raise ValueError(f"verifier omitted: {sorted(required - set(payload))}")
            passed_by = {c: bool(payload[f"{c}_passed"]) for c in criteria}
            ok = all(passed_by.values())
            reasons = [str(payload[f"{c}_reasoning"]) for c in criteria if ok or not passed_by[c]]
            verdict = Verdict(
                passed=ok, reasoning=" ".join(reasons),
                n_failed=sum(CRITERION_WEIGHT[c] for c, p in passed_by.items() if not p),
                retry_eligible=any(not passed_by[c] for c in RETRY_TRIGGERING),
                criteria=passed_by, claims=payload.get("claims", []), raw=raw)
            break
        except Truncated as e:
            last_error = e
            call = partial(chatgpt, max_tokens=escalate_tokens)
        except Exception as e:
            last_error = e

    if verdict is None:
        VERIFY_FAILURES.append({"question": question, "error": repr(last_error), "raw": raw})
        return Verdict(passed=None, reasoning=f"verifier_error: {last_error}", raw=raw)

    if verdict.passed and score_floor is not None and (chunks.empty or chunks.score.max() < score_floor):
        return Verdict(passed=False, n_failed=1, retry_eligible=True, criteria=verdict.criteria,
                       claims=verdict.claims, raw=raw,
                       reasoning=(f"retrieval override: verifier passed the draft, but the best retrieved "
                                  f"chunk scored below {score_floor}, so the grounding it was judged "
                                  f"against is weak."))
    return verdict


def cached_retrieve(question: str, top_k: int = TOP_K,
                    cache: dict | None = None,
                    retrieve_fn: Callable[..., pd.DataFrame] = retrieve) -> pd.DataFrame:
    if cache and question in cache:
        return cache[question][0]
    return relevance_gate(question, retrieve_fn(question, top_k=top_k))[0]


def merge_chunks(existing: pd.DataFrame, new: pd.DataFrame, question: str, top_k: int,
                 use_reranker: bool = True) -> pd.DataFrame:
    """Union by chunk_id (higher score wins), then re-order. Raw cosine is only
    calibrated within a single retrieval call, so scores from the original query
    and from the requery are not comparable -- the cross-encoder re-scores both
    sets against the same question, which is."""
    pool = (pd.concat([existing, new], ignore_index=True)
              .sort_values("score", ascending=False, kind="stable")
              .drop_duplicates("chunk_id", keep="first"))
    if use_reranker:
        return rerank(question, pool, top_k)
    return pool.head(top_k).assign(rank=range(1, min(top_k, len(pool)) + 1))

@dataclass
class Attempt:
    iteration: int
    kind: str
    answer: str
    chunks: pd.DataFrame
    verdict: Verdict

def answer_question(question: str, top_k: int = TOP_K,
                    retrieve_fn: Callable[..., pd.DataFrame] = retrieve,
                    check_applicability: bool = False,
                    max_iterations: int = MAX_ITERATIONS,
                    verify_enabled: bool = True,
                    gate_enabled: bool = True,
                    max_context_chars: int = MAX_CONTEXT_CHARS,
                    llm: Callable[[str, str], str] | None = None,
                    verifier_llm: Callable[[str, str], str] | None = None) -> dict:
    """retrieve -> draft -> verify -> (requery + redraft | abstain) -> best attempt.

    retrieve_fn is the swap point for the arms built earlier: `retrieve`,
    `retrieve_hyde_rerank`, or anything else taking (question, top_k=...).

    The verifier defaults to the gpt-4o-mini seam, not to `llm`. Falling back to
    the draft model made every open-weights arm mark its own homework: MedGemma's
    verdict JSON truncates at its 768-token draft budget, so both parse attempts
    fail and the row fails open with verification_passed=None. Pass verifier_llm=llm
    explicitly to get self-verification back.
    """
    llm = llm or draft_llm()
    verifier_llm = verifier_llm or default_verifier_llm
    chunks = retrieve_fn(question, top_k=top_k)

    gate_reasoning = ""
    if gate_enabled:
        chunks, gate_reasoning = relevance_gate(question, chunks)

    attempts: list[Attempt] = []
    prior, feedback, abstained, kind = None, "", False, "draft"

    if chunks.empty:
        verify_enabled, max_iterations, kind = False, 1, "no_context"

    for iteration in range(1, max_iterations + 1):
        answer = draft_answer(question, chunks, prior_draft=prior, feedback=feedback,
                              abstain=(kind == "abstain"), llm=llm,
                              max_context_chars=max_context_chars)
        # Same budget for the verifier: it has a 128k window and could take the full
        # block, but then it judges groundedness against excerpts the draft never saw
        # and marks a correct answer unsupported.
        verdict = (verify(question, chunks, answer,
                          check_applicability=check_applicability and kind != "abstain",
                          llm=verifier_llm, max_context_chars=max_context_chars)
                   if verify_enabled else Verdict(passed=True, reasoning="verification skipped"))
        attempts.append(Attempt(iteration, kind, answer, chunks, verdict))

        if verdict.passed is not False or iteration == max_iterations:
            break   # a pass, or a fail-open (None), both end the loop

        if verdict.failed(APPLICABILITY) and not abstained:
            prior, feedback, kind, abstained = answer, verdict.reasoning, "abstain", True
            continue
        if not verdict.retry_eligible:
            break

        requery = f"{question}\n\n{verdict.reasoning}"
        chunks = merge_chunks(chunks, retrieve_fn(requery, top_k=top_k), question, top_k)
        if gate_enabled:
            chunks, _ = relevance_gate(question, chunks)
        if chunks.empty:
            verify_enabled, kind = False, "no_context"
        else:
            kind = "redraft"
        prior, feedback = answer, verdict.reasoning

    best = min(attempts, key=lambda a: (a.verdict.n_failed, a.iteration))
    return {"question": question, "final_answer": best.answer, "chunks": best.chunks,
            "verdict": best.verdict, "iterations": len(attempts), "attempts": attempts,
            "gate_reasoning": gate_reasoning}


def first_draft_prompt(question: str, chunks: pd.DataFrame,
                       max_context_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Pass-1 half of draft_answer -- the redraft/abstain branches can't be batched
    because their prompts depend on a verdict that doesn't exist yet."""
    if chunks.empty:
        return NO_CONTEXT_USER_PROMPT.format(question=question)
    return DRAFT_PROMPT.format(question=question, context=format_context(chunks, max_context_chars))


def to_record(row: pd.Series, res: dict, max_context_chars: int = MAX_CONTEXT_CHARS) -> dict:
    chunks, v = res["chunks"], res["verdict"]
    record = row.to_dict()
    record.update({
        "generated_answer": res["final_answer"],
        "retrieved_context": format_context(chunks, max_context_chars),
        "citations": json.dumps([{"label": f"C{i}", "chunk_id": c.chunk_id, "source_file": c.source_file,
                                  "start_page": c.start_page, "end_page": c.end_page,
                                  "heading": c.heading, "score": c.score}
                                 for i, c in enumerate(chunks.itertuples(), 1)], ensure_ascii=False),
        "top_k_chunk_ids": json.dumps(chunks.chunk_id.tolist()),
        "top_k_scores": json.dumps([float(s) for s in chunks.score]),
        "verification_passed": v.passed,
        "verification_reasoning": v.reasoning,
        "verification_iterations": res["iterations"],
        "criteria_failed": json.dumps([c for c, p in (v.criteria or {}).items() if not p]),
        "final_kind": res["attempts"][-1].kind if res["attempts"] else "",
        "gate_reasoning": res.get("gate_reasoning", "")
    })
    return record

def answer_many(qa: pd.DataFrame, out_path: Path, question_col: str = "question",
                resume: bool = True, retries: int = 3, **kwargs) -> pd.DataFrame:
    done = set()
    if resume and out_path.exists():
        done = set(pd.read_csv(out_path)[question_col])
        print(f"resuming: {len(done)} rows already done")

    for _, row in tqdm(list(qa.iterrows()), desc=out_path.stem):
        if row[question_col] in done:
            continue
        for attempt in range(1, retries + 1):
            try:
                res = answer_question(row[question_col], **kwargs)
                if res["final_answer"].strip():
                    break
            except Exception as e:
                print(f"  [{type(e).__name__}: {e}] attempt {attempt}/{retries}")
                res = None
            time.sleep(2 ** attempt)
        if not res or not res["final_answer"].strip():
            print(f"  giving up on: {row[question_col][:60]}")
            continue
        header = not out_path.exists()
        # to_record re-formats the context for the retrieved_context column; give it the
        # arm's budget so the CSV shows what the model was actually handed.
        pd.DataFrame([to_record(row, res, kwargs.get("max_context_chars", MAX_CONTEXT_CHARS))]
                     ).to_csv(out_path, mode="a", header=header, index=False)

    return pd.read_csv(out_path)


def answer_many_batched(qa: pd.DataFrame, out_path: Path, cache: dict | None = None,
                        batch_size: int = 8, max_tokens: int = 768,
                        question_col: str = "question", llm: HFChat | None = None,
                        retrieve_fn: Callable[..., pd.DataFrame] = retrieve,
                        max_context_chars: int = MAX_CONTEXT_CHARS,
                        check_applicability: bool = False, **kwargs) -> pd.DataFrame:
    cache = cache if cache is not None else {}
    llm = llm if llm is not None else draft_llm().func
    done = set(pd.read_csv(out_path)[question_col]) if out_path.exists() else set()
    rows = [r for _, r in qa.iterrows() if r[question_col] not in done]
    print(f"{len(done)} done, {len(rows)} to go")

    # Prompts run 174..2950 tokens on this corpus. Left padding pads every row up to
    # the longest in its batch and then attends over that padding at every decode
    # step, so batch by length. Output order is untouched -- the verify loop below
    # walks `rows`, and drafts is keyed by question.
    prompts = {r[question_col]: first_draft_prompt(r[question_col], cache[r[question_col]][0],
                                                   max_context_chars=max_context_chars)
               for r in rows}
    order = sorted(prompts, key=lambda q: len(prompts[q]))

    drafts: dict[str, str] = {}
    for i in tqdm(range(0, len(order), batch_size), desc="draft"):
        qs = order[i:i + batch_size]
        for q, ans in zip(qs, llm.batch(SYSTEM_PROMPT, [prompts[q] for q in qs],
                                        max_tokens=max_tokens)):
            drafts[q] = trim_tail(ans.strip())

    for r in tqdm(rows, desc="verify"):
        q = r[question_col]
        chunks, gate_reasoning = cache[q]
        answer = drafts[q]
        kind = "no_context" if chunks.empty else "draft"
        verdict = (Verdict(passed=True, reasoning="verification skipped") if chunks.empty
                   else verify(q, chunks, answer, check_applicability=check_applicability,
                               max_context_chars=max_context_chars))

        if verdict.passed is False:
            # Forward llm and retrieve_fn: without them the redraft silently came from
            # draft_llm() (MedGemma) under a plain retrieval, so a --model openbio
            # --retrieval hyde arm answered its hardest rows as a different arm.
            res = answer_question(q, retrieve_fn=partial(cached_retrieve, cache=cache,
                                                         retrieve_fn=retrieve_fn),
                                  gate_enabled=False,
                                  llm=partial(llm, max_tokens=max_tokens, truncate_ok=True),
                                  max_context_chars=max_context_chars,
                                  check_applicability=check_applicability, **kwargs)
        else:
            res = {"question": q, "final_answer": answer, "chunks": chunks, "verdict": verdict,
                   "iterations": 1, "attempts": [Attempt(1, kind, answer, chunks, verdict)],
                   "gate_reasoning": gate_reasoning}

        if not res["final_answer"].strip():
            print(f"  empty answer: {q[:60]}")
            continue
        pd.DataFrame([to_record(r, res, max_context_chars)]).to_csv(
            out_path, mode="a", header=not out_path.exists(), index=False)

    return pd.read_csv(out_path)

def loop_summary(out: pd.DataFrame) -> pd.Series:
    failed = out.criteria_failed.apply(json.loads)
    return pd.Series({
        "rows": len(out),
        "verifier passed": (out.verification_passed == True).sum(),
        "verifier failed": (out.verification_passed == False).sum(),
        "failed open (None)": out.verification_passed.isna().sum(),
        "took >1 iteration": (out.verification_iterations > 1).sum(),
        "ended on a redraft": (out.final_kind == "redraft").sum(),
        "ended on an abstention": (out.final_kind == "abstain").sum(),
        "answered without excerpts": (out.final_kind == "no_context").sum(),
        **{f"failed: {c}": failed.apply(lambda f: c in f).sum()
           for c in VERIFY_CRITERIA + (APPLICABILITY,)},
    })
