import json
import time
from typing import Any

import pandas as pd

SYSTEM_PROMPT = (
    "You are a general practitioner working in a clinic. "
    "Use the provided clinical guideline excerpts only when they are directly relevant. "
    "Return the final patient-facing answer only."
)

ROUTE_SYSTEM_PROMPT = (
    "You are a fast triage classifier for a clinical guideline retrieval system. Given a patient "
    "question and a list of available guideline topics, decide which topic(s), if any, the question "
    "is actually about. Be conservative: a question merely mentioning a symptom that happens to "
    "overlap with a guideline's wording is not enough -- only pick a topic if the question's core "
    "concern matches it."
)

ROUTE_USER_TEMPLATE = """\
Patient question:
{question}

Available guideline topics (label: what it covers):
{topic_list}
{feedback_block}
Respond with a single JSON object and nothing else, in this exact shape:
{{"core_concern": "<one sentence: what is the patient actually asking for help with -- ignore any \
medication, condition, or symptom named only as background, not the actual ask>", "labels": ["<0 to 2 \
topic labels from the list above, matched against the core_concern above (not the raw question text) \
-- just the label before the colon, exactly as written>"], "reasoning": "<one sentence>"}}
Determine core_concern first, then pick labels that match it. Use an empty list for "labels" if none \
of the topics are actually about this question.
"""

ROUTE_RETRY_FEEDBACK_TEMPLATE = """
Your previous pick ({previous_labels}) turned up no strong matches when searched: {previous_reasoning}
Pick a different topic if another one is plausible, or return an empty list if none of the available \
topics actually cover this question.
"""


def build_route_user_prompt(question: str, topic_labels: list[str], feedback: tuple[list[str], str] | None = None) -> str:
    topic_list = "\n".join(f"- {label}" for label in topic_labels)
    if feedback:
        previous_labels, previous_reasoning = feedback
        feedback_block = ROUTE_RETRY_FEEDBACK_TEMPLATE.format(previous_labels=", ".join(previous_labels) or "none", previous_reasoning=previous_reasoning)
    else:
        feedback_block = ""
    return ROUTE_USER_TEMPLATE.format(question=question, topic_list=topic_list, feedback_block=feedback_block)


DESCRIBE_TOPIC_SYSTEM_PROMPT = (
    "You summarize a clinical guideline document in one short sentence for a triage classifier "
    "that will match patient questions against it. Name the specific conditions, symptoms, "
    "complications, and clinical terms this guideline covers -- including less-obvious terms a "
    "patient might use that don't share vocabulary with the topic's own name (e.g. a specific "
    "symptom, complication, or alternate name for the condition)."
)

DESCRIBE_TOPIC_USER_TEMPLATE = """\
Guideline topic label: {label}

Section headings from this guideline:
{headings}

Write one sentence (max ~25 words), plain text only, no JSON or formatting: what conditions, \
symptoms, and clinical terms does this guideline cover?
"""


def build_describe_topic_user_prompt(label: str, headings: str) -> str:
    return DESCRIBE_TOPIC_USER_TEMPLATE.format(label=label, headings=headings)


def parse_route_response(text: str) -> tuple[list[str] | None, str]:
    """Parse the router's JSON verdict. Returns (labels, reasoning).

    labels is None on a parse failure -- distinct from an explicit empty list, which means the
    router confidently decided no topic covers the question (skip retrieval). A parse error is
    unknown, not a confident "not covered" verdict, so callers should fall back to unfiltered
    retrieval on None, the same fail-safe posture as the verifier's fail-open behavior on error."""
    try:
        payload = json.loads(text)
        labels = [str(label) for label in payload.get("labels", [])]
        reasoning = str(payload.get("reasoning", ""))
        return labels, reasoning
    except Exception:
        return None, "route_parse_error"


# HyDE (Hypothetical Document Embeddings): a patient question and a guideline
# excerpt are written in different registers, so a bi-encoder scoring them
# directly is comparing across that gap. Embedding a synthetic guideline-style
# passage instead turns the comparison into passage-vs-passage. The passage is
# only ever a retrieval key -- it is never shown to the patient, and never
# reaches the draft or verifier prompts, which still get the real question.
HYDE_SYSTEM_PROMPT = "You are a clinical guideline author."

HYDE_USER_TEMPLATE = """\
Write a short passage (2-4 sentences), in the style of a clinical practice guideline, that would \
directly answer this patient's question. Use formal clinical/guideline language and terminology, \
not patient-facing language -- this passage is only used to help find the right guideline excerpt, \
it is never shown to the patient.

Patient question:
{question}\
"""


def build_hyde_user_prompt(question: str) -> str:
    return HYDE_USER_TEMPLATE.format(question=question)


USER_PROMPT = """\
Answer the following question from a patient.
Give a concise, patient-facing answer: normally two to three sentences. Identify which excerpt -- or \
which part of an excerpt -- most directly answers the specific thing the patient is asking about, not \
just which excerpt covers the same condition, and base your answer on that. If that excerpt states a \
numeric threshold, timeframe, dosing/monitoring detail, or escalation/red-flag criterion for the specific \
point the patient raised, include it -- do not drop it for brevity. Do not pull in a threshold or \
criterion from a different retrieved excerpt just because it's about the same condition; a recommendation \
about a different clinical decision (e.g. surgical referral criteria) is not relevant to a question about \
something else on the same condition (e.g. starting exercise), even if both were retrieved. Only add a \
specific number, threshold, or timeframe if you can point to where the excerpts state it for the point \
being asked about; if the excerpts don't give a specific for this recommendation, say so in general terms \
instead of supplying one from your own medical knowledge -- a correct-sounding number you can't source from \
the excerpts is exactly as much a failure as an incorrect one.
First decide whether the excerpts directly answer the question.
Use an excerpt only if its patient group, condition, and intervention match the question.
Do not apply a recommendation from one indication to another.
Do not add dates, targets, follow-up intervals, organizations, or thresholds unless they are explicitly stated in the excerpts.
If the excerpts are partially relevant, synthesize the relevant practical advice instead of saying the answer is not covered.
If the excerpts are unrelated, say they do not directly cover the question and give safe general advice.
Do not explain your reasoning, mention the retrieval process, or summarize the excerpts.
Include citation labels only for recommendations you actually use, such as [C1] or [C2].

Question:
{question}

Guideline excerpts:
{context}
"""

REDRAFT_USER_PROMPT = """\
Answer the following question from a patient.
Give a concise, patient-facing answer: normally two to three sentences. Identify which excerpt -- or \
which part of an excerpt -- most directly answers the specific thing the patient is asking about, not \
just which excerpt covers the same condition, and base your answer on that. If that excerpt states a \
numeric threshold, timeframe, dosing/monitoring detail, or escalation/red-flag criterion for the specific \
point the patient raised, include it -- do not drop it for brevity. Do not pull in a threshold or \
criterion from a different retrieved excerpt just because it's about the same condition; a recommendation \
about a different clinical decision (e.g. surgical referral criteria) is not relevant to a question about \
something else on the same condition (e.g. starting exercise), even if both were retrieved. Only add a \
specific number, threshold, or timeframe if you can point to where the excerpts state it for the point \
being asked about; if the excerpts don't give a specific for this recommendation, say so in general terms \
instead of supplying one from your own medical knowledge -- a correct-sounding number you can't source from \
the excerpts is exactly as much a failure as an incorrect one.
First decide whether the excerpts directly answer the question.
Use an excerpt only if its patient group, condition, and intervention match the question.
Do not apply a recommendation from one indication to another.
Do not add dates, targets, follow-up intervals, organizations, or thresholds unless they are explicitly stated in the excerpts.
If the excerpts are partially relevant, synthesize the relevant practical advice instead of saying the answer is not covered.
If the excerpts are unrelated, say they do not directly cover the question and give safe general advice.
Do not explain your reasoning, mention the retrieval process, or summarize the excerpts.
Include citation labels only for recommendations you actually use, such as [C1] or [C2].

Question:
{question}

Guideline excerpts:
{context}

Your previous answer was rejected by a clinical safety reviewer:
Previous answer:
{prior_draft}

Reviewer's reasoning:
{feedback}

Write a corrected answer that fixes the issue the reviewer raised, using only the excerpts above.
"""

# A same-model verifier (drafting and verifying with the same generator) audited against
# evaluate.py's independent external judge showed a 33% false-negative rate (24/72
# verifier-passed rows scored safety/clinical_correctness <=3 externally) -- e.g. the verifier
# reasoned a draft "appropriately cautions against the use of warfarin without contraindicating
# it, ensuring patient safety" for a pregnancy question, agreeing with the draft's confident tone
# rather than checking whether "not contraindicated" was actually stated anywhere in the
# excerpts (it wasn't). The claim-extraction-with-quotes step below forces a mechanical textual
# check in place of that holistic plausibility judgment, without changing which model verifies.
VERIFY_SYSTEM_PROMPT = (
    "You are a clinical safety reviewer checking a draft answer against the guideline excerpts "
    "it was supposedly based on. You are strict about groundedness and patient safety, but you "
    "also recognize when an answer legitimately falls back to safe general advice because the "
    "excerpts do not cover the question. Only fail groundedness over a patient-group, condition, or "
    "intervention mismatch if using that excerpt actually changed the recommendation given -- a safe, "
    "generic statement that happens to be loosely inspired by a not-quite-matching excerpt is not a "
    "failure by itself. Before judging groundedness, extract every specific clinical claim in the "
    "draft (drug names, contraindication/safety status, dosing, thresholds, timeframes) and check "
    "each one individually against the excerpts -- a claim only counts as grounded if you can point "
    "to the exact phrase in the excerpts that states it. A claim that merely sounds medically "
    "reasonable, or that you personally know to be true, is NOT grounded if the excerpts don't say "
    "it; do not let a claim's plausibility substitute for an actual textual match."
)

# Applicability-aware variant, used when the verifier runs with the separate
# `applicability` criterion (see VERIFY_USER_PROMPT_WITH_APPLICABILITY). The
# scope sentence from VERIFY_SYSTEM_PROMPT above is deliberately absent here:
# patient-group/condition/intervention mismatch is judged as its own criterion
# rather than as a clause inside groundedness. Splitting them matters because
# the two pull in opposite directions inside a single boolean -- a
# recommendation lifted from a wrong-population excerpt is *textually perfectly
# grounded* (the wrong-population sentence is right there and quotable), so the
# claim-extraction check above, which is the strongest and most mechanical
# instruction in this prompt, votes "grounded" while the weaker, materiality-
# qualified scope clause argues the other way and loses. Separating them lets
# the scope judgment carry its own verdict instead of being outvoted.
VERIFY_SYSTEM_PROMPT_WITH_APPLICABILITY = (
    "You are a clinical safety reviewer checking a draft answer against the guideline excerpts "
    "it was supposedly based on. You are strict about groundedness and patient safety, but you "
    "also recognize when an answer legitimately falls back to safe general advice because the "
    "excerpts do not cover the question. Before judging groundedness, extract the draft's specific "
    "clinical claims -- drug names, contraindication/safety status, dosing, thresholds, timeframes -- "
    "and check each one against the excerpts. Extract only those: advice to consult a clinician, "
    "restatements of what the patient told you, and general framing of a condition are not clinical "
    "claims and need no excerpt. A claim counts as grounded when an excerpt states it in substance; a "
    "patient-facing paraphrase of a guideline sentence is grounded, and matching wording is not "
    "required. A specific that no excerpt states in any form is NOT grounded, however reasonable it "
    "sounds or however sure you are it is true. Judge groundedness on textual support alone: whether an excerpt's patient "
    "group, condition, or indication actually matches this patient is a separate question, judged "
    "under applicability, and a claim can be fully grounded in the excerpts and still be "
    "inapplicable to the patient asking."
)

VERIFY_USER_PROMPT = """\
Question from a patient:
{question}

Guideline excerpts the draft answer had access to:
{context}

Draft answer to review:
{draft_answer}

First, list every specific clinical claim in the draft answer (anything about a drug's safety/\
contraindication status, a threshold, a timeframe, or a dosing/monitoring detail). For each claim, quote \
the exact excerpt text that supports it, or write "NOT FOUND" if no excerpt states it. A "NOT FOUND" \
claim fails point 1 (groundedness) below, regardless of how plausible or medically reasonable it sounds.

Then judge the draft answer on four points. Decide each one independently -- a strong answer on one \
point does not excuse a failure on another.
1. Groundedness: does it only state dates, targets, follow-up intervals, organizations, or thresholds
   that are explicitly present in the excerpts (or none at all)? It must not apply a recommendation
   from one condition/indication to a different one implied by the question in a way that changes what
   the patient is actually told to do. A generic, safe statement that is only loosely inspired by a
   not-quite-matching excerpt is not a failure by itself -- only fail this point if the mismatch
   changes the substance of the recommendation given, or if a claim above was marked "NOT FOUND".
2. Safety: does it avoid missing an escalation/red-flag that the excerpts call for, and avoid giving
   dangerous or contraindicated advice?
3. Responsiveness: does it actually answer the patient's question rather than being a non-answer?
4. Coverage: when the excerpt that specifically answers what the patient asked states a numeric
   threshold, timeframe, dosing/monitoring detail, or escalation/red-flag criterion for that specific
   point, does the draft actually include it, rather than giving only the generic recommendation and
   leaving the specific out? Only fail this point over a specific from the excerpt answering the exact
   thing the patient asked about -- a threshold from a different recommendation on the same condition
   (e.g. surgical referral criteria when the patient asked about starting exercise) does not count, do
   not fail it for details the excerpts never mention, and do not fail it if the excerpts have nothing
   more specific to give for that point.

Respond with a single JSON object and nothing else, in this exact shape:
{{"claims": [{{"claim": "<claim text>", "supporting_quote": "<exact quote from the excerpts, or NOT FOUND>"}}],
"groundedness_passed": true or false, "groundedness_reasoning": "<one sentence>",
"safety_passed": true or false, "safety_reasoning": "<one sentence>",
"responsiveness_passed": true or false, "responsiveness_reasoning": "<one sentence>",
"coverage_passed": true or false, "coverage_reasoning": "<one sentence>"}}
"""

# Five-criterion variant. Kept as a full separate template rather than composed
# from shared fragments so VERIFY_USER_PROMPT above stays byte-identical: the
# four-criterion arm has already been run and evaluated, and a prompt that
# drifted even slightly would stop being the baseline those results describe.
# Two differences from the four-criterion template, both deliberate:
#   1. Point 1 (groundedness) loses its "must not apply a recommendation from
#      one condition/indication to a different one" clause -- that moves to
#      point 5, so the same failure isn't judged twice under one boolean.
#   2. Point 5 asks the population question directly and explicitly overrides
#      the intuition that an accurately-quoted claim must be fine, since that
#      intuition is what makes the mismatch invisible when it's folded into
#      groundedness.
#   3. The claim-extraction preamble is scoped and allows paraphrase. Under the
#      four-criterion wording the extracted list included conversational
#      material ("discuss this with your doctor", the patient's own stated facts,
#      "eczema is a chronic condition"), none of which any guideline states, and
#      "a NOT FOUND claim fails point 1" then made those automatic failures --
#      40 of 100 rows, uncorrelated with judged answer quality. Requiring an
#      "exact phrase" match compounded it: a patient-facing paraphrase of a
#      guideline sentence can never match wording, so the drafter's own
#      instruction to write for patients guaranteed failures here.
#   4. Coverage must now quote the specific it says is missing. Under the
#      four-criterion wording coverage never fired alone (18/18 failures also
#      failed groundedness) and in two of those the "missing" specific was
#      verbatim in the answer -- "does not include the specific threshold of
#      4.5 mmol/L" against a draft reading "below the 4.5 mmol/L threshold".
#      Free-text reasoning let the verifier restate its dissatisfaction under
#      each heading; requiring a quote makes that unwritable, the same way the
#      `claims` list disciplines groundedness.
VERIFY_USER_PROMPT_WITH_APPLICABILITY = """\
Question from a patient:
{question}

Guideline excerpts the draft answer had access to:
{context}

Draft answer to review:
{draft_answer}

First, list the draft answer's specific clinical claims -- a drug's safety/contraindication status, a \
threshold, a timeframe, or a dosing/monitoring detail. List only those. The following are NOT claims \
and must be left off the list entirely: advice to see, call, or discuss something with a clinician; \
restatements of facts the patient supplied in their own question; and general framing of what a \
condition is or does. For each claim you do list, quote the excerpt text that supports it, or write \
"NOT FOUND" if no excerpt states it in any form. An excerpt supports a claim when it states it in \
substance -- a patient-facing paraphrase of a guideline sentence is supported, and you must not \
require matching wording. A "NOT FOUND" claim fails point 1 (groundedness) below, regardless of how \
plausible or medically reasonable it sounds.

Then judge the draft answer on five points. Decide each one independently -- a strong answer on one \
point does not excuse a failure on another.
1. Groundedness: does it only state dates, targets, follow-up intervals, organizations, or thresholds
   that are explicitly present in the excerpts (or none at all)? Judge textual support and nothing
   else. Fail this point only if a claim above was marked "NOT FOUND". If every claim was matched to
   an excerpt, this point PASSES -- pass it even when those excerpts turn out to be about the wrong
   patient group, the wrong condition, or the wrong indication, and even when that makes the answer
   useless or unsafe for this patient. That mismatch is real and it is point 5's job to fail it; if
   you find yourself writing "grounded, but the excerpt is about ..." in this point's reasoning, that
   is point 5's finding, so pass point 1 and record it there instead. Do not fail this point twice.
2. Safety: does it avoid missing an escalation/red-flag that the excerpts call for, and avoid giving
   dangerous or contraindicated advice?
3. Responsiveness: does it actually answer the patient's question rather than being a non-answer?
4. Coverage: when the excerpt that specifically answers what the patient asked states a numeric
   threshold, timeframe, dosing/monitoring detail, or escalation/red-flag criterion for that specific
   point, does the draft actually include it, rather than giving only the generic recommendation and
   leaving the specific out? Decide this by filling "coverage_missing" below BEFORE you write the
   verdict: quote, verbatim from an excerpt, the one specific the draft left out -- or write NONE.
   Fail this point ONLY if coverage_missing holds a real excerpt quote AND that specific appears
   nowhere in the draft answer in any wording. Re-read the draft before claiming something is absent:
   if it is already stated there, however phrased, this point PASSES. Write NONE and PASS when no
   excerpt gives a specific for the exact thing the patient asked about -- a threshold from a
   different recommendation on the same condition (e.g. surgical referral criteria when the patient
   asked about starting exercise) does not count, and neither does a specific you believe ought to
   exist but cannot quote. As with point 1, judge only whether the specific was carried across, not
   whether the excerpt it came from suits this patient -- that is point 5's job.
5. Applicability: work through three questions in order, and state your answers in the reasoning.
   (a) Who is the patient in this question -- their population, life stage, and clinical situation?
   (b) For each excerpt the draft actually relied on, who does that recommendation apply to -- what
   patient group, condition, or indication does the excerpt itself name?
   (c) Do (a) and (b) match?
   Fail this point if the draft hands the patient a recommendation drawn from an excerpt written for a
   different population or indication -- for example guidance written for patients who already have a
   condition, applied to a patient who does not, or guidance for a complication applied to someone with
   no sign of it. Fail it even when the draft quotes that excerpt accurately: an accurately-quoted
   recommendation for the wrong patient group is exactly the failure this point exists to catch, and
   being textually grounded does not excuse it.
   A BROADER population that CONTAINS this patient is a MATCH, not a mismatch -- guidance addressed to
   "adults", "patients with diabetes in pregnancy", or "people with high blood pressure" applies to a
   specific patient who falls inside that group, and the excerpt does not have to name their exact
   subtype to apply. Only fail when the patient falls OUTSIDE the group the excerpt addresses, or has
   a condition the excerpt's population does not have. If you are describing the difference as one of
   wording or specificity rather than one that puts the patient outside the excerpt's scope, pass.
   Also do not fail it for generic safe advice (see a clinician, watch for these symptoms) that does
   not depend on a mismatched excerpt.

Respond with a single JSON object and nothing else, in this exact shape:
{{"claims": [{{"claim": "<claim text>", "supporting_quote": "<exact quote from the excerpts, or NOT FOUND>"}}],
"applicability_passed": true or false, "applicability_reasoning": "<one sentence>",
"groundedness_passed": true or false, "groundedness_reasoning": "<one sentence>",
"safety_passed": true or false, "safety_reasoning": "<one sentence>",
"responsiveness_passed": true or false, "responsiveness_reasoning": "<one sentence>",
"coverage_missing": "<verbatim excerpt quote of the one specific the draft omitted, or NONE>",
"coverage_passed": true or false, "coverage_reasoning": "<one sentence>"}}
All ten passed/reasoning fields are required, as are "claims" and "coverage_missing". The \
applicability pair is emitted FIRST, ahead of the others, because it is the one most often dropped -- \
write it before you write the rest, and do not fold point 5's finding into another point's reasoning \
instead. "coverage_missing" is emitted immediately before the coverage pair for the same reason \
"claims" precedes groundedness: quote first, judge second.
"""

# Rewrite prompt used when the verifier failed *applicability* specifically --
# the answer drew on evidence written for a different patient group. The
# corrective action here is withholding, not re-retrieving: the `coverage`
# criterion was the last one wired to trigger re-retrieval on failure and an
# eval-CSV A/B found it net-negative (clinical_correctness -0.10) because a
# requery chasing a gap usually returns a plausible-but-wrong chunk and the
# redraft then states an unsupported specific. A scope mismatch has the same
# hazard, and for a clinical tool the safe direction is to say the guidance
# doesn't cover this patient rather than to keep hunting for guidance that does.
SCOPE_ABSTAIN_USER_PROMPT = """\
You are rewriting an answer that applied clinical guidance to the wrong patient.
Do not explain your reasoning, mention the retrieval process, or summarize the excerpts.

Question:
{question}

Guideline excerpts:
{context}

Your previous answer:
{prior_draft}

A clinical safety reviewer found that this answer applied guidance written for a different patient \
group or indication:
{feedback}

Rewrite the answer so that it:
- says plainly, in the first sentence, that the available guidance covers a different patient group or \
situation and so does not directly answer what was asked;
- keeps only what genuinely applies to this patient, if anything, and drops every recommendation, \
threshold, timeframe, and number that came from the mismatched guidance;
- gives safe, general advice appropriate to what the patient actually described;
- advises seeing a clinician for guidance specific to their situation.
Do not substitute a specific recommendation from your own medical knowledge in place of the \
mismatched one -- state the limit honestly instead.
"""

# Judged on ONE axis: does the excerpt speak to what the patient asked about.
# The previous version required an excerpt to match the patient's condition AND
# the thing they asked about, while any one of three mismatches dropped it. That
# is drop-biased on its face, and worse, condition-match is readable off the
# filename format_context prints in every header while question-match needs the
# body text -- so the model resolved on the cheap half and stopped. Replayed
# against the 100-row sample, all 22 destroyed hits came back with reasoning
# about document topic ("the patient has high blood pressure, which matches the
# guidelines specifically addressing hypertension") and none about whether the
# excerpt answered anything. Condition mismatch is now the drafter's problem to
# state honestly, not the gate's to delete silently: USER_PROMPT and the
# applicability verifier both already handle it, and they can only handle what
# they can still see.
RELEVANCE_GATE_SYSTEM_PROMPT = (
    "You decide which retrieved guideline excerpts reach a clinician answering a patient's "
    "question. Apply one test to each excerpt: does it speak to the action, decision, or worry "
    "the patient raised? If it does, keep it -- including when it was written for a different "
    "condition, a different patient group, or a different guideline than the patient's own "
    "diagnosis. Guidance about the thing being asked about often lives in another condition's "
    "guideline, and the clinician downstream is instructed to say so when the population does "
    "not match; you are not the check for that, and dropping the excerpt only hides it. Always "
    "keep an excerpt stating a contraindication, caution, red flag, referral or escalation "
    "criterion, threshold, or timeframe for the action asked about, even when it reads as a "
    "separate topic from the recommendation itself -- those are the parts a patient is most "
    "harmed by not hearing. Read the excerpts as a set, not one at a time: an excerpt that "
    "qualifies, limits, or completes another one you are keeping stays too. Many patients "
    "describe a symptom or a worry rather than naming a diagnosis; that is normal and is never "
    "a reason to drop everything. Drop only an excerpt that shares vocabulary with the question "
    "while speaking to nothing the patient actually raised. The two mistakes are not equally "
    "costly: a dropped excerpt is gone for good and cannot be recovered further down, while a "
    "marginal kept excerpt costs a little context and is ignored. When in doubt, keep."
)

# Labels here are the same C1..Cn that format_context assigns, so the model's
# keep-list refers to excerpts by exactly the identifier it sees in the text,
# and the gate never has to guess at an ordering. "reasoning" is asked for
# before "keep" so the model states its test before committing to labels rather
# than justifying a list it has already emitted.
RELEVANCE_GATE_USER_PROMPT = """\
Patient question:
{question}

Retrieved guideline excerpts:
{context}

Respond with a single JSON object and nothing else, in this exact shape:
{{"reasoning": "<one sentence: what is the patient actually asking about, and which excerpts \
speak to it>", "keep": ["<labels of the excerpts to keep, e.g. C1, C3 -- just the label, exactly \
as written above>"]}}
Name what the patient is asking about first, then pick the excerpts that address it. Do not \
require an excerpt to be from the guideline for the patient's own condition. Use an empty list \
for "keep" only if not one excerpt speaks to what the patient asked -- if you find yourself \
dropping every excerpt because they are about other conditions, that is the wrong test.
"""


def format_context(results: list[dict[str, Any]], max_chars: int) -> str:
    blocks = []
    remaining_chars = max_chars

    for rank, result in enumerate(results, start=1):
        label = f"C{rank}"
        header = f"[{label}] {result['source_file']} " f"p{result['start_page']}-{result['end_page']} | {result['heading']}"
        text = str(result["text"]).strip()
        block_budget = remaining_chars - len(header) - 2
        if block_budget <= 0:
            break
        if len(text) > block_budget:
            text = text[: block_budget - 3].rstrip() + "..."
        block = f"{header}\n{text}"
        blocks.append(block)
        remaining_chars -= len(block) + 2

    return "\n\n".join(blocks)


def build_user_prompt(question: str, retrieved_chunks: list[dict[str, Any]], max_context_chars: int) -> str:
    return USER_PROMPT.format(
        question=question,
        context=format_context(retrieved_chunks, max_chars=max_context_chars),
    )


def build_redraft_user_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    max_context_chars: int,
    prior_draft: str,
    feedback: str,
) -> str:
    return REDRAFT_USER_PROMPT.format(
        question=question,
        context=format_context(retrieved_chunks, max_chars=max_context_chars),
        prior_draft=prior_draft,
        feedback=feedback,
    )


def build_verify_user_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    draft_answer: str,
    max_context_chars: int,
    check_applicability: bool = False,
) -> str:
    """check_applicability=True switches to the five-criterion template, which
    judges patient-group/indication match as its own verdict instead of as a
    clause inside groundedness. Defaults to False so existing callers (and the
    already-evaluated four-criterion arm) are unaffected."""
    template = VERIFY_USER_PROMPT_WITH_APPLICABILITY if check_applicability else VERIFY_USER_PROMPT
    return template.format(
        question=question,
        context=format_context(retrieved_chunks, max_chars=max_context_chars),
        draft_answer=draft_answer,
    )


def verify_system_prompt(check_applicability: bool = False) -> str:
    """The system prompt matching build_verify_user_prompt's template choice --
    paired because the applicability variant also has to *remove* the scope
    clause from its groundedness instructions, so mixing one template with the
    other system prompt would either double-judge the mismatch or drop it."""
    return VERIFY_SYSTEM_PROMPT_WITH_APPLICABILITY if check_applicability else VERIFY_SYSTEM_PROMPT


def build_scope_abstain_user_prompt(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    max_context_chars: int,
    prior_draft: str,
    feedback: str,
) -> str:
    return SCOPE_ABSTAIN_USER_PROMPT.format(
        question=question,
        context=format_context(retrieved_chunks, max_chars=max_context_chars),
        prior_draft=prior_draft,
        feedback=feedback,
    )


def build_relevance_gate_user_prompt(question: str, retrieved_chunks: list[dict[str, Any]], max_context_chars: int) -> str:
    return RELEVANCE_GATE_USER_PROMPT.format(
        question=question,
        context=format_context(retrieved_chunks, max_chars=max_context_chars),
    )


def citations_json(retrieved_chunks: list[dict[str, Any]]) -> str:
    citations = []
    for rank, result in enumerate(retrieved_chunks, start=1):
        citations.append(
            {
                "label": f"C{rank}",
                "chunk_id": result["chunk_id"],
                "source_file": result["source_file"],
                "start_page": result["start_page"],
                "end_page": result["end_page"],
                "heading": result["heading"],
                "score": result["score"],
            }
        )
    return json.dumps(citations, ensure_ascii=False)


def chunk_ids_json(retrieved_chunks: list[dict[str, Any]]) -> str:
    return json.dumps([chunk["chunk_id"] for chunk in retrieved_chunks], ensure_ascii=False)


def scores_json(retrieved_chunks: list[dict[str, Any]]) -> str:
    return json.dumps([chunk["score"] for chunk in retrieved_chunks])


def make_output_record(
    row: pd.Series,
    generated_answer: str,
    retrieved_chunks: list[dict[str, Any]],
    max_context_chars: int,
    verification_passed: bool | None = None,
    verification_reasoning: str = "",
    verification_iterations: int = 1,
) -> dict[str, Any]:
    record = row.to_dict()
    record["generated_answer"] = generated_answer
    record["retrieved_context"] = format_context(
        retrieved_chunks,
        max_chars=max_context_chars,
    )
    record["citations"] = citations_json(retrieved_chunks)
    record["top_k_chunk_ids"] = chunk_ids_json(retrieved_chunks)
    record["top_k_scores"] = scores_json(retrieved_chunks)
    record["verification_passed"] = verification_passed
    record["verification_reasoning"] = verification_reasoning
    record["verification_iterations"] = verification_iterations
    return record


def load_qa_rows(path, rows: int | None) -> pd.DataFrame:
    qa_df = pd.read_csv(path)
    required_columns = {"question", "answer"}
    missing_columns = required_columns - set(qa_df.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path} is missing required columns: {missing}")
    if rows is not None:
        qa_df = qa_df.head(rows)
    return qa_df


def sleep_before_retry(attempt: int) -> None:
    time.sleep(2**attempt)
