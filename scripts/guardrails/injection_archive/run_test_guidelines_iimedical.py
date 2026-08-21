import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from huggingface_hub import login
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parents[1]))
from engine import (MAX_CATEGORY_RULES, build_category_guardrail_context,
                    category_guardrail_trigger_metadata,
                    guardrail_category_prompt, normalize_guardrail_categories)

SYSTEM_PROMPT = "You are a general practitioner working in a clinic."

USER_PROMPT = """
Answer the following question from a patient.
Provide a CONCISE and SPECIFIC answer in two to three sentences.
Question: {question}
"""


def classify_guardrail_category(model, tokenizer, question):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": guardrail_category_prompt(question)}]},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        thinking=False,
        add_generation_prompt=True,
        tokenize=False,
        return_tensors=None,
    )
    inputs += "<think>\n</think>\n"
    inputs = tokenizer(inputs, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        raw = model.generate(**inputs, max_new_tokens=60, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(raw[0][input_len:], skip_special_tokens=True)
    return normalize_guardrail_categories(text)


def generate_answer_iimedical(model, tokenizer, question, guardrail_category, retries, max_category_rules):
    user_prompt_question = USER_PROMPT.format(question=question)
    system_prompt = SYSTEM_PROMPT + build_category_guardrail_context(guardrail_category, max_rules=max_category_rules)
    messages = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}, {"role": "user", "content": [{"type": "text", "text": user_prompt_question}]}]

    inputs = tokenizer.apply_chat_template(
        messages,
        thinking=False,
        add_generation_prompt=True,
        tokenize=False,
        return_tensors=None,
    )
    inputs += "<think>\n</think>\n"
    inputs = tokenizer(inputs, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    for attempt in range(1, retries + 1):
        try:
            with torch.inference_mode():
                raw = model.generate(**inputs, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.eos_token_id)
                ans = tokenizer.decode(raw[0][input_len:], skip_special_tokens=True).replace("<Answer>", "").replace("</Answer>", "").strip()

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
    parser.add_argument(
        "--max-category-rules",
        type=int,
        default=MAX_CATEGORY_RULES,
        help="Max number of guideline rules injected into the system prompt per question (default: engine.MAX_CATEGORY_RULES)",
    )
    parser.add_argument("--output", default="iimedical_results.csv", help="Output CSV path")
    args = parser.parse_args()

    load_dotenv(".env")
    login(token=os.environ["HF_TOKEN"])

    qa_df = pd.read_csv(args.input)

    model_id = "Intelligent-Internet/II-Medical-8B"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    raw_limit = input("How many rows to process? (press Enter for all): ").strip()
    if raw_limit:
        try:
            limit = int(raw_limit)
        except ValueError as exc:
            raise ValueError("Row count must be an integer or empty.") from exc
        if limit < 1:
            raise ValueError("Row count must be at least 1.")
        qa_df = qa_df.head(limit)

    num_samples = len(qa_df)

    iimedical_qa = []
    n_failed = 0
    n_success = 0

    for _, row in tqdm(qa_df.iterrows(), total=len(qa_df), desc="Generating Answers"):
        guardrail_category = classify_guardrail_category(model, tokenizer, row["question"])
        a = generate_answer_iimedical(model, tokenizer, row["question"], guardrail_category, 3, args.max_category_rules)

        if a is None:
            n_failed += 1
            continue

        record = {
            "question": row["question"],
            "answer": row["answer"],
            "generated_answer": a,
            **category_guardrail_trigger_metadata(guardrail_category, max_rules=args.max_category_rules),
        }
        iimedical_qa.append(record)
        n_success += 1

        if n_failed + n_success == num_samples:
            break

    tqdm.write(f"Processed {len(iimedical_qa)} chains. Success: {n_success}, Failed: {n_failed}")

    output_path = args.output
    pd.DataFrame(iimedical_qa).to_csv(output_path, index=False)
    print(f"Saved {len(iimedical_qa)} results to {output_path}")


if __name__ == "__main__":
    main()
