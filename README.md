# R1-Zero Reproduction — Qwen2.5 + GRPO on GSM8K

A minimal reproduction of the **DeepSeek-R1-Zero** recipe: pure reinforcement learning
(no SFT), a **rule-based reward**, and the **GRPO** algorithm, applied to a Qwen2.5 base
model on GSM8K. Training runs on a **single 24 GB GPU** using **LoRA** on top of the
[verl](https://github.com/volcengine/verl) framework.

The goal is not just higher accuracy but to watch **chain-of-thought behavior emerge**:
the model learning to reason inside `<think>...</think>` and give its final answer as
`\(\boxed{N}\)`, growing longer, more structured solutions over training.

## Results

**Qwen2.5-1.5B**, GRPO + LoRA, evaluated on the **full GSM8K test set (1,319 problems)** with
vLLM, **greedy decoding** (`temperature=0.0`, `max_new_tokens=1024`). `base` is the untuned
model; `trained` is the same model after **699 GRPO steps**. Both use the identical prompt and
scoring pipeline (`src/my_reward.py`), so the numbers are directly comparable.


| Metric                                      |  Base | Trained (step 699) |        Δ |
| ------------------------------------------- | ----: | -----------------: | --------: |
| **Accuracy** (pass@1, box-gated)            | 18.7% |          **80.0%** | **+61.3** |
| `<think>…</think>` tag rate                |  0.0% |              99.1% |     +99.1 |
| Correct order (`<think>…</think>…\boxed`) |  0.0% |              98.9% |     +98.9 |
| Numbered-steps rate                         | 44.7% |             100.0% |     +55.3 |
| Display-math rate                           | 31.0% |              97.2% |     +66.2 |
| Perfect-format rate                         |  0.0% |               0.0% |       0.0 |
| Avg answer boxes / sample                   |  0.52 |               8.09 |      +7.6 |
| Generation-truncated rate                   | 70.5% |             100.0% |     +29.5 |
| Avg output length (tokens)                  |   801 |         1024 (cap) |        — |

> [!NOTE]
> **The core R1-Zero effect worked.** Pure RL (no SFT) lifted GSM8K accuracy **18.7% → 80.0%**
> and grew the target reasoning format *from scratch*: the base model never emits `<think>`
> tags (0%), while the trained model reasons inside `<think>…</think>` with numbered steps and
> display math (~99%) and answers with `\(\boxed{N}\)`. Structure and accuracy both emerged
> from a rule-based reward alone.

> [!WARNING]
> **A degeneration remains.** The trained model solves the problem correctly on the first
> pass, then **repeats the whole solution block until it hits the 1024-token cap** — every
> output is truncated (100%) and carries ~8 answer boxes, so `perfect-format rate` is 0%
> (perfect requires exactly one `<think>`/`</think>`/`\boxed`). Accuracy is unaffected (the
> first box is correct), but the outputs are wasteful.
>
> The current reward doesn't catch this: its repetition penalty only scans *consecutive word
> n-grams (≤8 words)* — so it kills short "the answer is 5 the answer is 5" loops (base:
> 12.1% → trained: 0.5%) but **misses block-level repetition** (an ~80-word solution has a
> period far larger than 8 words), and the truncation proxy ("no `\boxed{}`") never fires
> because these outputs *do* contain boxes. Fixing it means penalizing block-level repetition
> (e.g. `avg boxes/sample > 1`) and giving the reward a real truncation signal. See
> [`docs/reward_design_lessons.md`](docs/reward_design_lessons.md).

<details>
<summary>Sample — trained model: correct solution, then the block repeats (truncated at the cap)</summary>

```text
Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast ... How much does she make daily?

Let's break down the problem step by step ...
   Eggs left for the market = 16 - 3 - 4 = 9
   Revenue = 9 x 2 = 18
Therefore, ... \[ \boxed{18} \]

<think>
1. Total eggs per day. \[ 16 \]
...
5. Revenue. \[ 9 \times 2 = 18 \]
</think>
The final answer is \(\boxed{18}\).

<think>                      <-- the entire block above repeats ~8x until the 1024-token cap
1. Total eggs per day. \[ 16 \]
...
```

</details>

Reproduce: `results/base_vllm.{txt,json}` and `results/trained699_vllm.{txt,json}`
(regenerate with `python src/evaluation/run_eval.py` per model).

## Repository layout

```
src/
  paths.py                # SINGLE source of truth for all paths (data / models / checkpoints).
                          #   Python imports it; train.bash sources it via `python src/paths.py
                          #   --export`. Change a path once here and everything follows.
  my_reward.py            # Task core: answer extraction + scoring + verl reward.
                          #   Single source of truth, shared by training AND all eval backends.
                          #   Stdlib-only (verl loads it by path).
  preprocess_gsm8k.py     # Build data/gsm8k/*.parquet; defines the shared SYSTEM_PROMPT.
  download_model.py       # Download the base model into models/.
  evaluation/             # Config-driven, backend-agnostic evaluation.
    config.py             #   EvalConfig + CONFIG — all knobs set in code (no CLI/env).
    core.py               #   Dataset load, unified scoring/metrics, report + results files.
    backends.py           #   generate_vllm(...) / generate_transformers(...) — load HF model directly.
    run_eval.py           #   Entry point.
  tools/
    merge_ckpt.py         # Merge an FSDP+LoRA checkpoint into a standard HF model dir (CPU-only).
scripts/
  train.bash              # GRPO LoRA training via verl.
docs/
  wandb_metrics_guide.md         # How to read the wandb training curves.
  tuning_and_memory_guide.md     # Tuning advice + fitting larger models on 24 GB.
results/                  # Evaluation outputs (json + txt), created at runtime.
models/ data/ checkpoints/  # Base model, processed data, training checkpoints.
```

## Setup

- Python env with **verl**, **`TransferQueue==0.1.8`** (needed by verl's V1 task runner),
  **vLLM**, **transformers**, **datasets**, and **flash-attn**.
- Flash attention is used throughout: training (`attn_implementation=flash_attention_2`,
  `use_remove_padding=True`) and vLLM rollout (`VLLM_ATTENTION_BACKEND=FLASH_ATTN`).

## Workflow

1. **Download the base model**

   ```bash
   python src/download_model.py           # -> models/Qwen2.5-1.5B
   ```
2. **Build the dataset** (writes `data/gsm8k/{train,test}.parquet` using `SYSTEM_PROMPT`)

   ```bash
   python src/preprocess_gsm8k.py
   ```
3. **Train** (single-GPU GRPO + LoRA; writes FSDP checkpoints under `checkpoints/`)

   ```bash
   bash scripts/train.bash
   ```

   Change `EXP_NAME` in the script to start a fresh experiment; keeping it the same
   auto-resumes from the latest checkpoint.
4. **Merge a checkpoint into a standard HF model** (evaluation loads this directly)

   ```bash
   # Set CHECKPOINT (the global_step_N dir to merge) in src/paths.py, then:
   python src/tools/merge_ckpt.py           # -> <CHECKPOINT>/merged_hf
   ```

   The script auto-locates the FSDP shard under `actor/` (searching recursively if needed) and
   merges the LoRA weights. For multi-shard (multi-GPU) checkpoints use verl's own merger:
   `python -m verl.model_merger merge --backend fsdp --local_dir <ckpt>/actor --target_dir <out>`.
5. **Evaluate**

   ```bash
   # Edit src/evaluation/config.py: set model_path (a merged HF dir), num_samples, backend.
   python src/evaluation/run_eval.py
   ```

   Results are written to `results/<run_name>_<backend>.json` and `.txt`.

   To compare **base vs trained**, run twice with different `model_path` / `run_name`
   (e.g. `run_name="base"` pointing at `models/Qwen2.5-1.5B`, then `run_name="trained"`
   pointing at the merged checkpoint) and compare the two result files.

## Evaluation configuration

All evaluation settings live in `src/evaluation/config.py` (`EvalConfig`), set in code:


| field                                                       | meaning                                                            |
| ----------------------------------------------------------- | ------------------------------------------------------------------ |
| `model_path`                                                | Already-merged HF dir or HF repo id. Loaded directly (no merging). |
| `run_name`                                                  | Label used in the output filenames.                                |
| `backend`                                                   | `"vllm"` (GPU, fast) or `"transformers"` (GPU/CPU).                |
| `device`,`dtype`                                            | transformers backend;`device="cpu"` forces float32.                |
| `num_samples`                                               | `0` = full test set (1319); otherwise the first N (shuffled).      |
| `max_new_tokens`,`temperature`,`top_p`,`repetition_penalty` | generation controls (`temperature=0` = greedy).                    |
| `batch_size`,`seed`,`preview`                               | transformers batch size; shuffle seed; #samples to print/save.     |

## Unified scoring criteria

Every backend judges responses through the **same** code path, so vLLM / GPU / CPU numbers
are directly comparable:

- **Prompt**: `SYSTEM_PROMPT` in `src/preprocess_gsm8k.py` (identical in training data and
  eval) — a system message that states the format (numbered step-by-step reasoning inside
  `<think>...</think>`, display math `\[ ... \]`, final answer as `\(\boxed{N}\)`) **and gives
  one worked example**; the user turn carries only the question.
- **Extraction + scoring**: `src/my_reward.py` — `score_sample(text, gt)` and `_extract_answer`,
  the same helpers the training reward (`compute_score`) uses.

The **reward** is **box-gated accuracy** plus small, presence-based format bonuses and two
penalties (positive bonuses cap at +0.24, always below the correctness reward of 1.0):
correctness counts only when the answer is inside `\(\boxed{N}\)`; a stepped format bonus adds
`<think>/</think>` tags, correct `<think>…</think>…\boxed` order, and a "perfect" (each appears
exactly once) tier, and only a perfect format unlocks the chain-of-thought bonuses (numbered
steps / display math / multi-line). No `\boxed{}` at all is treated as truncation (format 0,
−0.1), and an N-gram phrase repeated >4× in a row is penalized (−0.1). No explicit length
reward. See `docs/reward_design_lessons.md` for the why.

Reported eval metrics: accuracy (pass@1, box-gated), generation-truncated rate (real: hit the
cap without EOS), no-box rate (the reward's truncation proxy), repetition rate, tag / order /
perfect-format rates, numbered-steps / display-math / multiline rates, average boxes per
sample (`>1` flags repetition), and average output length (tokens).
