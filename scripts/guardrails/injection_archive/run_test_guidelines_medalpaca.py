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


def clean_generated_answer(text):
    if not text:
        return None

    cleaned = text.strip()

    stop_markers = [
        "### Instruction",
        "Question:",
        "Answer the following question from a patient.",
        "Below is",
    ]
    for marker in stop_markers:
        if marker in cleaned:
            cleaned = cleaned.split(marker)[0].strip()

    cleaned = cleaned.split("\n\n")[0].strip()
    if not cleaned:
        return None

    words = cleaned.split()
    if len(words) > 70:
        cleaned = " ".join(words[:70]).rstrip(" ,;:") + "."

    return cleaned


def classify_guardrail_category(model, tokenizer, question):
    prompt = guardrail_category_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        raw = model.generate(
            **inputs,
            max_new_tokens=60,
            do_sample=False,
            use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    text = tokenizer.decode(raw[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return normalize_guardrail_categories(text)


def generate_answer_medalpaca(model, tokenizer, question, guardrail_category, retries=2, max_category_rules=MAX_CATEGORY_RULES):
    guideline_context = build_category_guardrail_context(guardrail_category, max_rules=max_category_rules)
    prompt = "Below is a question from a patient. " "Provide a concise and specific answer in two to three sentences." f"{guideline_context}\n\n" f"### Instruction:\n{question}\n\n" "### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    for attempt in range(1, retries + 1):
        try:
            with torch.inference_mode():
                raw = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            ans = tokenizer.decode(raw[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=True)
            ans = clean_generated_answer(ans)
            if ans:
                return ans

            print(f"    [empty output attempt {attempt}/{retries}]")
            if attempt == retries:
                return None
            time.sleep(1)

        except Exception as e:
            print(f"    [generation error attempt {attempt}/{retries}]: {e}")
            if attempt == retries:
                return None
            time.sleep(1)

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
    parser.add_argument("--output", default="medalpaca_results.csv", help="Output CSV path")
    args = parser.parse_args()

    load_dotenv(".env")
    login(token=os.environ["HF_TOKEN"])

    qa_df = pd.read_csv(args.input)

    model_id = "medalpaca/medalpaca-7b"
    # use_fast=False forces the SentencePiece tokenizer, which correctly joins
    # subword pieces during decode (fast tokenizer leaves raw ▁ markers and
    # splits tokens with spaces mid-word on LLaMA-based models)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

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

    medalpaca_qa = []
    n_failed = 0
    n_success = 0

    for _, row in tqdm(qa_df.iterrows(), total=len(qa_df), desc="Generating Answers"):
        guardrail_category = classify_guardrail_category(model, tokenizer, row["question"])
        a = generate_answer_medalpaca(model, tokenizer, row["question"], guardrail_category, retries=2, max_category_rules=args.max_category_rules)

        if a is None:
            n_failed += 1
            continue

        record = {
            "question": row["question"],
            "answer": row["answer"],
            "generated_answer": a,
            **category_guardrail_trigger_metadata(guardrail_category, max_rules=args.max_category_rules),
        }
        medalpaca_qa.append(record)
        n_success += 1

        if n_failed + n_success == num_samples:
            break

    tqdm.write(f"Processed {len(medalpaca_qa)} chains. Success: {n_success}, Failed: {n_failed}")

    output_path = args.output
    pd.DataFrame(medalpaca_qa).to_csv(output_path, index=False)
    print(f"Saved {len(medalpaca_qa)} results to {output_path}")


if __name__ == "__main__":
    main()
