# Injection runners (archived, frozen)

These are the guarded model runners from the earlier **injection** approach: each one classified a
patient question into guideline disease categories and inserted the matched rules into the model's
hidden system prompt *before* generation, to steer the answer.

They are **frozen and no longer runnable**. They import helpers that were removed from
`scripts/guardrails/engine.py` when guardrails became a post-hoc checker
(`build_category_guardrail_context`, `category_guardrail_trigger_metadata`, `MAX_CATEGORY_RULES`).
Running one now fails at import.

They are kept because they produced the result sets still in the repository:

- `dataset/results/guidelines_guardrails/`
- `dataset/results/guidelines_guardrails_augmented/`
- `dataset/results/guidelines_guardrails_augmented_cap4exp/`
- `dataset/results/guidelines_guardrails_augmented_cap12exp/`
- `dataset/results/guidelines_guardrails_archive/`

Those CSVs carry `guardrail_category`, `guardrail_triggered`, `guardrail_rule_count`, and
`guardrail_rule_ids`, which describe the rules injected *before* generation — they say nothing about
whether the generated answer complied. That question is what the current checker
(`scripts/guardrails/check_outputs.py`) answers.

To revive this approach, restore the deleted engine helpers from git history
(`git log -- scripts/guardrails/engine.py`).
