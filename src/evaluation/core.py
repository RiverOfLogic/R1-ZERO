"""Backend-agnostic evaluation core: dataset, unified scoring, report, and results file.

All backends (vLLM / transformers) produce a uniform list of (text, gen_len) pairs and hand
them here, so the scoring criteria are identical regardless of backend. The prompt
(`SYSTEM_PROMPT`) and the scoring (`my_reward.score_sample`) are the single source of truth,
shared with the training reward.
"""
import os
import json
import datetime

from datasets import load_dataset

from my_reward import score_sample, _extract_answer
from preprocess_gsm8k import extract_gt, SYSTEM_PROMPT


def load_test(cfg):
    """Load the GSM8K test split as (questions, ground_truths)."""
    test = load_dataset("openai/gsm8k", "main")["test"]
    if cfg.num_samples:
        test = test.shuffle(seed=cfg.seed).select(range(min(cfg.num_samples, len(test))))
    questions = [e["question"] for e in test]
    ground_truths = [extract_gt(e["answer"]) for e in test]
    return questions, ground_truths


def build_messages(questions):
    """Build chat messages identical to the training data: shared system prompt + question."""
    return [
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
        for q in questions
    ]


def score_all(pairs, questions, ground_truths, cfg):
    """Score generations and aggregate metrics.

    Args:
        pairs: list of (generated_text, generated_token_len, gen_truncated), one per question.
    Returns:
        (metrics dict, previews list).
    """
    n = len(pairs)
    correct = tot_len = tot_nbox = 0
    gen_trunc = no_box = repeated = tags = order = perfect = steps = math = multiline = 0
    previews = []

    for (text, glen, gen_truncated), gt, q in zip(pairs, ground_truths, questions):
        s = score_sample(text, gt)
        correct += s["correct"]
        no_box += s["truncated"]               # reward proxy: no \boxed{}
        repeated += s["repeated"]
        tags += s["has_tags"]
        order += s["order_ok"]
        perfect += s["perfect"]
        steps += s["has_steps"]
        math += s["has_math"]
        multiline += s["multiline"]
        tot_nbox += s["n_boxed"]
        gen_trunc += bool(gen_truncated)       # real: generation hit the cap without EOS
        tot_len += glen

        if len(previews) < cfg.preview:
            previews.append({
                "question": q,            # full question, no truncation
                "gen": text,              # full model output, no truncation
                "pred": _extract_answer(text),
                "gt": gt,
                "correct": s["correct"],
                "perfect": s["perfect"],
                "repeated": s["repeated"],
                "no_box": s["truncated"],
                "gen_truncated": bool(gen_truncated),
                "n_boxed": s["n_boxed"],
                "len": glen,
            })

    metrics = {
        "n": n,
        "acc": correct / n,                         # box-gated pass@1
        "gen_truncated_rate": gen_trunc / n,        # real: hit length cap without EOS
        "no_box_rate": no_box / n,                  # reward's truncation proxy (no \boxed{})
        "repetition_rate": repeated / n,            # phrase repeated >4x in a row
        "tag_rate": tags / n,                       # <think> and </think> both present
        "order_rate": order / n,                    # <think>...</think>...\boxed order
        "perfect_rate": perfect / n,                # each tag/box exactly once
        "steps_rate": steps / n,                    # numbered chain-of-thought
        "math_rate": math / n,                      # display math \[ ... \]
        "multiline_rate": multiline / n,
        "avg_n_boxed": tot_nbox / n,                # >1 signals repetition/degeneration
        "avg_len": tot_len / n,                     # tokens (generation length)
    }
    return metrics, previews


def format_report(cfg, metrics, previews):
    """Render a human-readable report (used for both console and the .txt file)."""
    lines = []
    lines.append("=" * 60)
    lines.append(f"GSM8K test evaluation  |  run='{cfg.run_name}'  backend={cfg.backend}")
    lines.append(f"model: {cfg.model_path}")
    lines.append("=" * 60)
    lines.append(f"{'samples (n)':<24}{metrics['n']}")
    lines.append(f"{'accuracy (pass@1)':<24}{metrics['acc'] * 100:.1f}%  (box-gated)")
    lines.append(f"{'gen-truncated rate':<24}{metrics['gen_truncated_rate'] * 100:.1f}%  (hit cap, no EOS)")
    lines.append(f"{'no-box rate':<24}{metrics['no_box_rate'] * 100:.1f}%  (reward proxy)")
    lines.append(f"{'repetition rate':<24}{metrics['repetition_rate'] * 100:.1f}%  (phrase >4x)")
    lines.append(f"{'tag rate':<24}{metrics['tag_rate'] * 100:.1f}%  (<think> & </think>)")
    lines.append(f"{'order rate':<24}{metrics['order_rate'] * 100:.1f}%")
    lines.append(f"{'perfect-format rate':<24}{metrics['perfect_rate'] * 100:.1f}%")
    lines.append(f"{'numbered-steps rate':<24}{metrics['steps_rate'] * 100:.1f}%")
    lines.append(f"{'display-math rate':<24}{metrics['math_rate'] * 100:.1f}%")
    lines.append(f"{'multiline rate':<24}{metrics['multiline_rate'] * 100:.1f}%")
    lines.append(f"{'avg boxes / sample':<24}{metrics['avg_n_boxed']:.2f}  (>1 = repetition)")
    lines.append(f"{'avg output length':<24}{metrics['avg_len']:.0f} tokens")
    lines.append("=" * 60)

    for i, s in enumerate(previews):
        lines.append("#" * 60)
        lines.append(f"# sample {i + 1}  |  pred={s['pred']}  gt={s['gt']}  correct={s['correct']}  "
                     f"perfect={s['perfect']}  repeated={s['repeated']}  no_box={s['no_box']}  "
                     f"truncated={s['gen_truncated']}  n_boxed={s['n_boxed']}  len={s['len']}")
        lines.append("-" * 27 + " QUESTION " + "-" * 23)
        lines.append(s["question"])                 # full question
        lines.append("-" * 26 + " MODEL OUTPUT " + "-" * 20)
        lines.append(s["gen"])                       # full model output
        lines.append("")
    return "\n".join(lines)


def write_results(cfg, metrics, previews):
    """Write results as JSON (machine-readable) and TXT (human-readable) into output_dir."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    stem = f"{cfg.run_name}_{cfg.backend}"
    json_path = os.path.join(cfg.output_dir, f"{stem}.json")
    txt_path = os.path.join(cfg.output_dir, f"{stem}.txt")

    payload = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "config": {
            "model_path": cfg.model_path,
            "run_name": cfg.run_name,
            "backend": cfg.backend,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "num_samples": cfg.num_samples,
            "max_new_tokens": cfg.max_new_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "repetition_penalty": cfg.repetition_penalty,
            "batch_size": cfg.batch_size,
            "seed": cfg.seed,
        },
        "metrics": metrics,
        "previews": previews,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(format_report(cfg, metrics, previews))
    return json_path, txt_path
