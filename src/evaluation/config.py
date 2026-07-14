"""Evaluation configuration -- edit the fields here, then run `python src/evaluation/run_eval.py`.

Everything is set in code (no command-line flags, no environment variables). The model to
evaluate is chosen by `run_name`, which indexes into the MODELS registry below; the resolved
path must be an ALREADY-MERGED HF model directory (or an HF repo id). Evaluation loads it
directly and never merges a LoRA checkpoint (use `src/tools/merge_ckpt.py` for that).
"""
from dataclasses import dataclass

from paths import BASE_MODEL, MERGED_MODEL, RESULTS_DIR

# Registry of evaluable models, keyed by run_name. `run_name` selects one of these AND names
# the output files (results/<run_name>_<backend>.{json,txt}). Paths come from src/paths.py so
# they stay in sync with training / merging. Add entries as needed.
MODELS = {
    "base": BASE_MODEL,
    "trained": MERGED_MODEL,
}


@dataclass
class EvalConfig:
    # --- what to evaluate -------------------------------------------------------------
    # Pick which model to evaluate by its key in MODELS. This also names the output files.
    run_name: str = "base"      # "base" or "trained" (or any key you add to MODELS)

    # --- backend ----------------------------------------------------------------------
    backend: str = "transformers"          # "vllm" (GPU, fast) or "transformers" (GPU/CPU)
    device: str = "cuda"           # transformers only: "cuda" or "cpu"
    dtype: str = "bfloat16"        # transformers/vllm dtype; forced to float32 on CPU

    # --- dataset / sampling -----------------------------------------------------------
    num_samples: int = 100           # 0 = full GSM8K test set (1319); otherwise first N
    seed: int = 42                 # shuffle seed when num_samples > 0
    max_new_tokens: int = 2048
    temperature: float = 0.7       # sampling temp (0.0 = greedy); match training rollout (0.6~1.0)
    top_p: float = 0.9             # nucleus sampling (0.9~0.95); only used when temperature > 0
    repetition_penalty: float = 1.0  # 1.0 = off; kept off so eval decoding matches the rollout
    batch_size: int = 16           # transformers backend only

    # --- output -----------------------------------------------------------------------
    preview: int = 3               # how many sample generations to print / save
    output_dir: str = RESULTS_DIR

    @property
    def model_path(self):
        """Resolve the model path from run_name via the MODELS registry."""
        if self.run_name not in MODELS:
            raise KeyError(
                f"run_name={self.run_name!r} is not in MODELS "
                f"(known: {list(MODELS)}). Add it in config.py."
            )
        return MODELS[self.run_name]


# The single config instance the entry point reads. To switch models, change run_name here
# (or edit EvalConfig.run_name above), e.g.:  CONFIG = EvalConfig(run_name="base")
CONFIG = EvalConfig()
