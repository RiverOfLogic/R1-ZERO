"""Task definition for R1-Zero GSM8K: answer extraction, scoring, and the training reward.

This module is the single source of truth for how a model response is judged, shared by
BOTH the verl training reward (`compute_score`) and every evaluation backend
(vLLM / transformers). Keeping it stdlib-only matters: verl loads this file by path as a
custom reward function, so it must not import anything beyond the standard library.

Reward (v3), designed to kill the 1.5B degeneration loop (a correct answer followed by a
repetition tail that never emits EOS and hits the length cap):

    correct  = there is a \boxed{...} AND its value == ground_truth   (correctness is box-gated)
    truncated = no \boxed{} at all                                    (proxy: verl gives us no
                                                                        real truncation signal)
    repeated = some word phrase repeats >4x in a row

    score = 1.0 if correct else 0.0
    if truncated:            format = 0            ; score += -0.1
    else:                    format = stepped 0.05*3 + (CoT 0.03*3 only if format perfect)
                             score += format
    if repeated:             score += -0.1

No explicit length reward. Positive bonuses cap at +0.24 (< 1.0), so a correct answer always
outranks an incorrect-but-pretty one. See docs/reward_design_lessons.md for the why.
"""
import re

# Reflection / self-checking phrases; kept for monitoring how often the model "looks back".
REFLECTION_WORDS = [
    "wait", "let me", "reconsider", "recheck", "double-check", "actually",
    "hold on", "verify", "hmm", "but wait",
    "重新", "再算", "验证", "检查", "其实", "不对", "等等", "换个",
]

_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")                    # \boxed{...}
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)
_STEP = re.compile(r"(?m)^\s*\d+\s*[.\)、]")                       # numbered step: 1.  2)  3、
_DISPLAY_MATH = re.compile(r"\\\[.*?\\\]", re.DOTALL)            # display math \[ ... \]
# <think> before </think> before \boxed, non-greedy, whitespace/newline tolerant.
_ORDER = re.compile(r"<think>.*?</think>.*?\\boxed\s*\{[^{}]*\}", re.DOTALL | re.IGNORECASE)

# Reward magnitudes (all tunable in one place).
TRUNCATION_PENALTY = -0.1
REPETITION_PENALTY = -0.1
REPETITION_THRESHOLD = 4         # a phrase repeated MORE than this many times in a row = bad
FORMAT_TAG = 0.05                # <think> and </think> both present
FORMAT_ORDER = 0.05              # correct <think>...</think>...\boxed order
FORMAT_PERFECT = 0.05            # each tag / box appears exactly once
COT_EACH = 0.03                  # per CoT sub-bonus (steps / math / multiline), only when perfect


def count_reflection(text):
    """Count how many reflection phrases appear in `text` (case-insensitive)."""
    t = text.lower()
    return sum(t.count(w.lower()) for w in REFLECTION_WORDS)


def _num(s):
    """First numeric token in `s`, commas stripped, or None."""
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s)
    return m.group(0).replace(",", "") if m else None


def _extract_answer(text):
    """Lenient final-answer extraction for display/eval preview.

    Preference: the first \\boxed{...}, then a `#### N` marker, then the last number found.
    NOTE: reward correctness is box-gated (see `_score`); this lenient helper is only for the
    `pred` shown in previews, not for judging correctness.
    """
    boxed = _BOXED.findall(text)
    if boxed:
        return _num(boxed[0])
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def _max_consec_repeat(text, max_n=8):
    """Longest run of a word n-gram repeated back-to-back.

    For n-gram sizes 1..max_n, slide over the words and count how many times the same n-gram
    repeats consecutively; return the largest such run. A clean answer returns ~1; a loop like
    "so the answer is 5 so the answer is 5 ..." returns a large number.
    """
    words = text.split()
    L = len(words)
    best = 1
    for n in range(1, max_n + 1):
        if L < 2 * n:
            break
        i = 0
        while i + n <= L:
            gram = words[i:i + n]
            reps = 1
            j = i + n
            while words[j:j + n] == gram:
                reps += 1
                j += n
            if reps > best:
                best = reps
            i += 1
    return best


def _numeric_eq(pred, gt):
    """Numeric equality with a string fallback."""
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gt)) < 1e-6
    except (ValueError, TypeError):
        return pred == str(gt)


def _score(text, ground_truth):
    """Core judgement of one response. Returns primitive flags reused by reward and eval."""
    boxed = _BOXED.findall(text)
    n_boxed = len(boxed)

    # Correctness is box-gated: no box => not correct (prevents a bare-number loop from
    # scoring via lenient fallback extraction).
    correct = n_boxed >= 1 and _numeric_eq(_num(boxed[0]), ground_truth)

    n_open = len(_THINK_OPEN.findall(text))
    n_close = len(_THINK_CLOSE.findall(text))
    has_tags = n_open >= 1 and n_close >= 1
    order_ok = _ORDER.search(text) is not None
    perfect = has_tags and order_ok and n_open == 1 and n_close == 1 and n_boxed == 1

    max_repeat = _max_consec_repeat(text)

    return {
        "correct": bool(correct),
        "n_boxed": n_boxed,
        "truncated": n_boxed == 0,                          # proxy: no clean finished answer
        "has_tags": bool(has_tags),
        "order_ok": bool(order_ok),
        "perfect": bool(perfect),
        "has_steps": len(_STEP.findall(text)) >= 2,         # numbered chain-of-thought
        "has_math": _DISPLAY_MATH.search(text) is not None, # display math \[ ... \]
        "multiline": text.count("\n") >= 3,                 # multi-line layout
        "max_repeat": max_repeat,
        "repeated": max_repeat > REPETITION_THRESHOLD,
        "reflection": count_reflection(text),
    }


def score_sample(text, ground_truth):
    """Public scoring entry used by evaluation. Thin wrapper over `_score`."""
    return _score(text, ground_truth)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """verl custom reward: box-gated accuracy + stepped format + repetition/truncation penalties.

    Reward = 1.0 if the answer is boxed AND correct, else 0.0
           - 0.1 if truncated (no \\boxed{} at all; format forced to 0)
           + stepped format (only when a box exists):
                +0.05 <think> and </think> both present
                +0.05 correct order <think>...</think>...\\boxed
                +0.05 perfect: each of <think>, </think>, \\boxed appears exactly once
                +0.03 each numbered-steps / display-math / multiline -- ONLY if format is perfect
           - 0.1 if a word phrase repeats >4x in a row
    Positive bonuses cap at +0.24 (< 1.0) so correctness dominates. Extra fields go to wandb.
    """
    s = _score(solution_str, ground_truth)
    score = 1.0 if s["correct"] else 0.0

    if s["truncated"]:
        score += TRUNCATION_PENALTY
    else:
        fmt = 0.0
        if s["has_tags"]:
            fmt += FORMAT_TAG
        if s["order_ok"]:
            fmt += FORMAT_ORDER
        if s["perfect"]:
            fmt += FORMAT_PERFECT
        # CoT bonuses unlock only on a perfect format match.
        if fmt == FORMAT_TAG + FORMAT_ORDER + FORMAT_PERFECT:
            if s["has_steps"]:
                fmt += COT_EACH
            if s["has_math"]:
                fmt += COT_EACH
            if s["multiline"]:
                fmt += COT_EACH
        score += fmt

    if s["repeated"]:
        score += REPETITION_PENALTY

    return {
        "score": score,
        "acc": float(s["correct"]),
        "truncated": float(s["truncated"]),
        "has_tags": float(s["has_tags"]),
        "order_ok": float(s["order_ok"]),
        "perfect": float(s["perfect"]),
        "has_steps": float(s["has_steps"]),
        "has_math": float(s["has_math"]),
        "multiline": float(s["multiline"]),
        "repeated": float(s["repeated"]),
        "n_boxed": float(s["n_boxed"]),
    }
