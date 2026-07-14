"""Single source of truth for all repo paths.

Every script (Python AND scripts/train.bash) reads paths from here, so data / models /
checkpoints live in exactly ONE place -- change a path once and everything follows.

- Python:  `from paths import DATA_DIR, BASE_MODEL, MERGED_MODEL, ...`
           (works because entry points put `src/` on sys.path).
- Bash:    `eval "$(python3 src/paths.py --export)"` sources the same values as env vars.

REPO_ROOT is derived from this file's location, so it is correct on any machine
(Windows dev box or Linux training/eval container) with no edits.
"""
import os
import sys

# src/paths.py -> src/ -> repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- top-level directories -----------------------------------------------------------------
DATA_DIR = os.path.join(REPO_ROOT, "data", "gsm8k")        # preprocess output / train+val parquet
MODELS_DIR = os.path.join(REPO_ROOT, "models")             # downloaded base models
CHECKPOINTS_DIR = os.path.join(REPO_ROOT, "checkpoints")   # verl training checkpoints
RESULTS_DIR = os.path.join(REPO_ROOT, "results")           # evaluation outputs

# --- the specific model / checkpoint this project uses (edit these) -------------------------
MODEL_NAME = "Qwen2.5-1.5B"                                 # HF repo id is "Qwen/<MODEL_NAME>"
BASE_MODEL = os.path.join(MODELS_DIR, MODEL_NAME)          # downloaded base model dir
CHECKPOINT = os.path.join(CHECKPOINTS_DIR, "global_step_650")  # checkpoint to merge / evaluate
MERGED_MODEL = os.path.join(CHECKPOINT, "merged_hf")       # merged HF model (merge output = eval input)

# --- the custom reward function verl loads by file path ------------------------------------
REWARD_FN = os.path.join(REPO_ROOT, "src", "my_reward.py")

# Names exported to bash via `--export`.
_EXPORTED = [
    "REPO_ROOT", "DATA_DIR", "MODELS_DIR", "CHECKPOINTS_DIR", "RESULTS_DIR",
    "MODEL_NAME", "BASE_MODEL", "CHECKPOINT", "MERGED_MODEL", "REWARD_FN",
]


def _print_bash_exports():
    """Emit `export VAR="value"` lines so scripts/train.bash can source the same paths."""
    for name in _EXPORTED:
        print(f'export {name}="{globals()[name]}"')


if __name__ == "__main__":
    if "--export" in sys.argv:
        _print_bash_exports()
    else:
        for name in _EXPORTED:
            print(f"{name:16} {globals()[name]}")
