"""Same as run_test_guidelines_chatgpt.py, but injects rules from
rules_augmented.json (production rules.json + LLM-generated rule_proposals_llm.json)
instead of the production-only rule set. Used to smoke-test whether filling the
coverage gaps identified in generate_rules_from_qa_pages.py improves answer quality.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[1]))
import engine

engine.DEFAULT_RULES_PATH = Path(__file__).parents[1] / "rules_augmented.json"

from engine import (MAX_CATEGORY_RULES, build_category_guardrail_context,
                    category_guardrail_trigger_metadata,
                    guardrail_category_prompt, normalize_guardrail_categories)

SYSTEM_PROMPT = "You are a general practitioner working in a clinic."

USER_PROMPT = """
Answer the following question from a patient.
Provide a CONCISE and SPECIFIC answer in two to three sentences.
Question: {question}
"""


def classify_guardrail_category(client, question, retries):
    messages = [
        {"role": "system", "content": "You classify patient questions for guideline selection."},
        {"role": "user", "content": guardrail_category_prompt(question)},
    ]
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0,
                max_tokens=60,
            )
            text = response.choices[0].message.content if response.choices else None
            return normalize_guardrail_categories(text)
        except Exception as e:
            print(f"    [classification error attempt {attempt}/{retries}]: {e}")
            if attempt == retries:
                return None
            time.sleep(2**attempt)
    return None


def generate_answer_chatgpt(client, question, guardrail_category, retries, max_category_rules):
    user_prompt_question = USER_PROMPT.format(question=question)
    system_prompt = SYSTEM_PROMPT + build_category_guardrail_context(guardrail_category, max_rules=max_category_rules)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt_question},
    ]

    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0,
                max_tokens=256,
            )
            ans = response.choices[0].message.content if response.choices else None

            if ans:
                ans = ans.strip()
                if ans:
                    return ans

            print(f"    [empty output attempt {attempt}/{retries}]")
            if attempt == retries:
                return None
            time.sleep(2**attempt)

        except Exception as e:
            print(f"    [API error attempt {attempt}/{retries}]: {e}")
            if attempt == retries:
                return None
            time.sleep(2**attempt)

    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--limit", type=int, default=None, help="Number of rows to process (default: all)")
    parser.add_argument("--output", default="chatgpt_results.csv", help="Output CSV path")
    parser.add_argument(
        "--max-category-rules",
        type=int,
        default=MAX_CATEGORY_RULES,
        help="Max number of guideline rules injected into the system prompt per question (default: engine.MAX_CATEGORY_RULES)",
    )
    args = parser.parse_args()

    load_dotenv(".env")

    qa_df = pd.read_csv(args.input)
    if args.limit:
        qa_df = qa_df.head(args.limit)

    num_samples = len(qa_df)

    client = OpenAI()

    chatgpt_qa = []
    n_failed = 0
    n_success = 0

    for _, row in tqdm(qa_df.iterrows(), total=len(qa_df), desc="Generating Answers"):
        guardrail_category = classify_guardrail_category(client, row["question"], 3)
        a = generate_answer_chatgpt(client, row["question"], guardrail_category, 3, args.max_category_rules)

        if a is None:
            n_failed += 1
            continue

        record = {
            "question": row["question"],
            "answer": row["answer"],
            "generated_answer": a,
            **category_guardrail_trigger_metadata(guardrail_category, max_rules=args.max_category_rules),
        }
        chatgpt_qa.append(record)
        n_success += 1

        if n_failed + n_success == num_samples:
            break

    tqdm.write(f"Processed {len(chatgpt_qa)} chains. Success: {n_success}, Failed: {n_failed}")

    pd.DataFrame(chatgpt_qa).to_csv(args.output, index=False)
    print(f"Saved {len(chatgpt_qa)} results to {args.output}")


if __name__ == "__main__":
    main()
