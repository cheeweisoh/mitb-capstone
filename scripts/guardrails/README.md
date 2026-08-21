# Guideline Guardrails

Checks generated answers against the fixed clinical guideline rules in `rules.json` and flags the
rows that violate them.

```bash
uv run python scripts/guardrails/check_outputs.py dataset/results/<arm>/result/<file>.csv
```

## How a row is checked

1. **Topic selection.** An LLM classifies the **QA pair** into up to three guideline disease
   categories, or `none`. Reading the answer as well as the question matters — an answer often names
   the condition or drug class the question only alludes to.
2. **Rule selection.** Every rule tagged with a matched `disease_category` is pulled, ordered by
   severity. Uncapped by default; `--max-rules` caps it.
3. **Judging.** A judge assesses each rule, writing its reasoning before committing to a verdict of
   `not_applicable`, `compliant`, or `violation`. A violation must be either a **contradiction**
   (quoting the offending words from the answer) or a **missing_required_action** (quoting the words
   in the question that trigger the rule). Requiring the quote is what stops it flagging an answer
   merely for not reciting a rule.
4. **Verdict.** Only `violation` verdicts survive, filtered by `--min-severity` and
   `--violation-type`.

### Why contradictions are the default

`--violation-type` defaults to `contradiction`, the higher-precision half. Scored against
`scripts/evaluation/evaluate.py` on 100 unguarded rows:

| flagged as | n | mean eval score |
| --- | --- | --- |
| contradiction | 3 | 3.83 |
| missing_required_action only | 9 | 4.25 |
| not flagged | 88 | 4.74 |

A contradiction must quote the conflicting words out of the answer, so it is largely
self-evidencing. A missing_required_action rests on the judge's claim that the question triggered
the rule, which is where the observed false positives come from — most often asserting a trigger the
question never stated.

The cost is recall: contradictions were only 5 of 35 violations across 220 rows checked, and some
arms produce none at all. Use `--violation-type any` when measuring overall compliance rather than
hunting for wrong answers.

Because `rules.json` holds free-text clinical statements with no machine-checkable conditions, that
decision is model-judged, not deterministic — treat flagged rows as a review queue, not a score.

## Output

`<input>_guardrails.csv` — every original column, plus:

| column | value |
| --- | --- |
| `guardrail_violated` | `violated`, `clean`, or `no_rules_applied` |
| `guardrail_violated_rules` | pipe-joined ids of the violated rules |
| `guardrail_violation_details` | JSON: rule text, severity, quoted evidence, judge reasoning |

`no_rules_applied` means the classifier matched no category, so the row was never audited — roughly
13–15% of rows in practice. Keeping it distinct from `clean` stops unexamined rows from being
counted as passes.

`<input>_guardrails_flagged.csv` holds just the violated rows. Re-running resumes from the existing
output, keyed on `question`, so interrupted or failed rows are retried rather than recorded as
compliant.

Useful flags: `--violation-type any` widens the net to omissions as well (see above); `--min-severity
high` suppresses `medium` findings; `--rules rules_augmented.json` checks against the larger
LLM-proposed set; `--rows N` limits a run.

## Choosing the judge

`--model` takes either an OpenAI model id (default `gpt-5.4-mini`) or an `hf:` prefixed local
transformers model, routed through the same `HFChat` seam the RAG pipeline uses
(`scripts/rag/llms.py`):

```bash
--model gpt-4o-mini                 # OpenAI
--model hf:medgemma                 # local, from the llms.py registry
--model hf:iimedical                # likewise (openbio, meditron too)
--model hf:google/medgemma-4b-it    # any hub id
```

The prefix is explicit rather than inferred because `HFChat` accepts any hub id, so a bare name
cannot say which backend is meant. The API path holds the model to `response_format=json_object`
with a fixed seed; the local path has no such control, so its reply is primed with `{` and the JSON
object is sliced back out of whatever prose surrounds it.

Two cautions. The judge has to follow a multi-part protocol — assess each rule, reason before
verdict, emit strict JSON, quote verbatim — which is a different skill from answering medical
questions, so a small medical model is a weaker judge than a general instruct model of the same
size. And **flags are not comparable across judges**: on rows where `gpt-5.4-mini` found three
contradictions, `gpt-4o-mini` found one. Fix the judge for any comparison you intend to report.

## Prior approach

An earlier design injected the selected rules into the model's prompt *before* generation to steer
the answer. Those runners are frozen in `injection_archive/` — see its README. The
`dataset/results/guidelines_guardrails*/` result sets came from them, and their `guardrail_category`
/ `guardrail_triggered` columns describe what was injected, not whether the answer complied.

## Rule authoring workflow

1. Identify a recommendation that is explicit, narrow, and detectable from the available text.
2. Add its `id`, `severity`, `message`, `source` (document, page, recommendation), and
   `disease_category` to `rules.json`.
3. Have a clinician or suitably qualified reviewer compare the formal rule with the source.
4. Record clinical approval in version control before deploying the updated rule set.

LLMs can propose rules from `extraction_cache.json`, but proposed rules should be reviewed before
the updated file is deployed, and `message` text should be checked against the source PDF for
extraction artifacts (stray footnote numbers, table/figure captions with no actionable content)
before being added.
