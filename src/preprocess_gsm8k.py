import os

# One system prompt shared by training data AND evaluation, so the two never diverge.
# It both states the format requirements and shows a full worked EXAMPLE. The user turn then
# carries only the question. R1-Zero style: reasoning inside <think>...</think>, then the
# final answer as a single \(\boxed{N}\) -- exactly what my_reward.compute_score rewards.
SYSTEM_PROMPT = (
    "You are a careful math problem solver.\n"
    "Put ALL your step-by-step reasoning between <think> and </think>:\n"
    "- write numbered steps (1. 2. 3. ...), one per line;\n"
    "- show each key calculation as display math, e.g. \\[ 6 + 7 = 13 \\].\n"
    "After </think>, state the final answer in ONE sentence ending with \\(\\boxed{N}\\), "
    "where N is a single number.\n\n"
    "Example:\n"
    "Question: A shop sells pens at $2 each. Ann buys 3 pens and pays with a $10 bill. "
    "How much change does she get?\n"
    "<think>\n"
    "1. Total cost of the pens.\n"
    "\\[ 2 \\times 3 = 6 \\]\n"
    "2. Change from the $10 bill.\n"
    "\\[ 10 - 6 = 4 \\]\n"
    "</think>\n"
    "The final answer is \\(\\boxed{4}\\)."
)

def extract_gt(answer_text):
    if '####' not in answer_text:
        return answer_text.strip().replace(",", "")
    return answer_text.split('####')[-1].strip().replace(",", "")

def to_verl(example, idx, split="train"):
    q = example["question"]
    gt = extract_gt(example["answer"])
    return {
        "data_source": "openai/gsm8k",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
        ],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": gt},
        "extra_info": {"split": split, "index": idx},
    }


if __name__ == "__main__":
    from datasets import load_dataset
    from paths import DATA_DIR

    ds = load_dataset("openai/gsm8k", "main")

    # Shared data dir (src/paths.py), same one train.bash reads.
    out_dir = DATA_DIR
    os.makedirs(out_dir, exist_ok=True)

    for split in ds.keys():
        ds[split] = ds[split].map(
            to_verl,
            with_indices=True,
            fn_kwargs = {"split":split}
        )
        ds[split].to_parquet(os.path.join(out_dir, f"{split}.parquet"))
