import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch
from dotenv import load_dotenv
from huggingface_hub import login
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = "You are a general practitioner working in a clinic."

USER_PROMPT = """
Answer the following question from a patient.
Provide a CONCISE and SPECIFIC answer in two to three sentences.
Question: {question}
"""

MAX_NEW_TOKENS = 256


def build_prompt(tokenizer, question):
    user_prompt_question = USER_PROMPT.format(question=question)
    messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}, {"role": "user", "content": [{"type": "text", "text": user_prompt_question}]}]

    prompt = tokenizer.apply_chat_template(
        messages,
        thinking=False,
        add_generation_prompt=True,
        tokenize=False,
        return_tensors=None,
    )
    return prompt + "<think>\n</think>\n"


def clean_answer(text):
    return text.replace("<Answer>", "").replace("</Answer>", "").strip()


def assert_no_offload(model):
    """A single offloaded layer streams weights over PCIe on every token: ~10-30x slower."""
    device_map = getattr(model, "hf_device_map", None) or {}
    print(f"device map: {sorted({str(v) for v in device_map.values()})}")

    offloaded = [name for name, device in device_map.items() if str(device) in ("cpu", "disk")]
    if offloaded and (torch.cuda.is_available() or torch.backends.mps.is_available()):
        raise RuntimeError(
            f"{len(offloaded)} module(s) offloaded to cpu/disk (e.g. {offloaded[:3]}). "
            "Generation would be ~10-30x slower than a resident model. "
            "Use a GPU with more VRAM (L4 24GB / A100 40GB for 8B bf16)."
        )


def generate_answer_iimedical(model, tokenizer, question, retries):
    inputs = tokenizer(build_prompt(tokenizer, question), return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    for attempt in range(1, retries + 1):
        try:
            with torch.inference_mode():
                raw = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                ans = clean_answer(tokenizer.decode(raw[0][input_len:], skip_special_tokens=True))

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


def generate_answers_batch(model, tokenizer, questions):
    """One generate() call for the whole batch: weights are read once for all questions, not once each."""
    prompts = [build_prompt(tokenizer, q) for q in questions]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        raw = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)

    return [clean_answer(tokenizer.decode(row[input_len:], skip_special_tokens=True)) or None for row in raw]


def run_batched(qa_df, batch_size, batch_fn, single_fn, checkpoint_path=None):
    """Generate in length-sorted batches, checkpoint as we go, return results in the input row order."""
    ordered = qa_df.assign(_prompt_len=[len(q) for q in qa_df["question"]]).sort_values("_prompt_len")

    records = []
    n_failed = 0
    with tqdm(total=len(ordered), desc="Generating Answers") as bar:
        for start in range(0, len(ordered), batch_size):
            chunk = ordered.iloc[start : start + batch_size]

            try:
                answers = batch_fn(list(chunk["question"]))
            except Exception as e:
                tqdm.write(f"    [batch failed, falling back to single]: {e}")
                answers = [single_fn(q) for q in chunk["question"]]

            batch_records = []
            for (idx, row), answer in zip(chunk.iterrows(), answers):
                if answer is None:
                    answer = single_fn(row["question"])
                if answer is None:
                    n_failed += 1
                    continue
                batch_records.append({"_idx": idx, "question": row["question"], "answer": row["answer"], "generated_answer": answer})

            if batch_records and checkpoint_path is not None:
                pd.DataFrame(batch_records).to_csv(
                    checkpoint_path,
                    mode="a",
                    header=not Path(checkpoint_path).exists(),
                    index=False,
                )

            records.extend(batch_records)
            bar.update(len(chunk))

    results = pd.DataFrame(records, columns=["_idx", "question", "answer", "generated_answer"])
    return results.sort_values("_idx").drop(columns="_idx").reset_index(drop=True), n_failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--rows", type=int, default=None,
                        help="Number of rows to process (default: all)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Questions per generate() call (default: 16)")
    parser.add_argument("--output", default="iimedical_results.csv", help="Path to output CSV file")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    load_dotenv(".env")
    login(token=os.environ["HF_TOKEN"])

    qa_df = pd.read_csv(args.input)

    model_id = "Intelligent-Internet/II-Medical-8B"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    assert_no_offload(model)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"  # decoder-only: right padding corrupts the continuation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.rows is not None:
        if args.rows < 1:
            parser.error("--rows must be at least 1")
        qa_df = qa_df.head(args.rows)

    checkpoint_path = f"{args.output}.partial"
    Path(checkpoint_path).unlink(missing_ok=True)

    results, n_failed = run_batched(
        qa_df,
        args.batch_size,
        lambda questions: generate_answers_batch(model, tokenizer, questions),
        lambda question: generate_answer_iimedical(model, tokenizer, question, 3),
        checkpoint_path,
    )

    tqdm.write(f"Processed {len(results)} chains. Success: {len(results)}, Failed: {n_failed}")

    results.to_csv(args.output, index=False)
    Path(checkpoint_path).unlink(missing_ok=True)
    print(f"Saved {len(results)} results to {args.output}")


if __name__ == "__main__":
    main()
