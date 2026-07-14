"""Evaluation entry point.

Edit `src/evaluation/config.py`, then run from the repo root:

    python src/evaluation/run_eval.py

It evaluates a single (already-merged) model on GSM8K test with the configured backend,
prints a report, and writes results to `results/<run_name>_<backend>.{json,txt}`.
"""
import os
import sys

# Put src/ on the path so `my_reward` / `preprocess_gsm8k` (repo-root shared modules) and the
# `evaluation` package both import cleanly, regardless of the current working directory.
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from evaluation.config import CONFIG
from evaluation import core, backends


def main(cfg=CONFIG):
    questions, ground_truths = core.load_test(cfg)
    print(f"[eval] run='{cfg.run_name}' backend={cfg.backend} "
          f"n={len(questions)} max_new_tokens={cfg.max_new_tokens}")

    messages = core.build_messages(questions)
    pairs = backends.generate(cfg, messages)

    metrics, previews = core.score_all(pairs, questions, ground_truths, cfg)
    print("\n" + core.format_report(cfg, metrics, previews))

    json_path, txt_path = core.write_results(cfg, metrics, previews)
    print(f"[eval] results written to:\n  {json_path}\n  {txt_path}")


if __name__ == "__main__":
    main()
