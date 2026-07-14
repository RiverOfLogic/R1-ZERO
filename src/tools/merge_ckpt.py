"""Merge an (un-merged) FSDP(world_size=1) + LoRA checkpoint into a standard HF model dir.

Formula: W = base + (alpha / r) * (B @ A). PEFT-style keys are renamed to plain HF keys and
saved as a directory that transformers / vLLM can load directly (weights + tokenizer +
config). CPU-only -- no GPU and no verl required.

Which checkpoint to merge and where to write it come from the shared config (src/paths.py:
CHECKPOINT / MERGED_MODEL); only `DTYPE` is set locally. Run from the repo root:

    python src/tools/merge_ckpt.py

The output (MERGED_MODEL) is exactly what eval loads for run_name="trained", so no extra
wiring is needed after merging.
"""
import os
import sys
import json
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoConfig

# Put src/ on the path so the shared path config (src/paths.py) imports when run as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import CHECKPOINT, MERGED_MODEL

# ---- configuration ------------------------------------------------------------------------
# Which checkpoint / where to write come from the shared config (src/paths.py); only dtype is
# local. To merge a different step, edit CHECKPOINT in src/paths.py.
CKPT_DIR = CHECKPOINT      # checkpoint to merge
OUT_DIR = MERGED_MODEL     # output HF directory (also the eval "trained" model)
DTYPE = "bfloat16"         # bfloat16 / float16 / float32
# -------------------------------------------------------------------------------------------

# Non-weight files copied verbatim from the checkpoint's huggingface/ folder (copying avoids
# AutoTokenizer re-serialization quirks on some transformers versions).
_TOK_FILES = [
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
]


def _find_actor(ckpt_dir):
    """A verl checkpoint usually has an actor/ subdir; accept an actor dir directly too."""
    sub = os.path.join(ckpt_dir, "actor")
    return sub if os.path.isdir(sub) else ckpt_dir


def _copy_clean_tokenizer_config(src, dst):
    """Copy tokenizer_config.json, dropping an `extra_special_tokens` value that is a list.

    Newer transformers may serialize `extra_special_tokens` as a JSON list, but older
    transformers expect a dict and crash with `'list' object has no attribute 'keys'` when
    loading (e.g. under vLLM on the eval box). The tokens are already in
    `added_tokens_decoder`, so the field is redundant and safe to drop.
    """
    import json

    try:
        with open(src, encoding="utf-8") as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, OSError):
        shutil.copy2(src, dst)                      # not valid JSON -> copy verbatim
        return
    if isinstance(cfg.get("extra_special_tokens"), list):
        cfg.pop("extra_special_tokens")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def merge(ckpt_dir, out_dir, dtype):
    actor = _find_actor(ckpt_dir)
    hf_dir = os.path.join(actor, "huggingface")
    shard = os.path.join(actor, "model_world_size_1_rank_0.pt")
    if not os.path.exists(shard):
        raise FileNotFoundError(f"model shard not found: {shard}")

    # LoRA scaling = alpha / r (from the saved meta; defaults to 1.0).
    scaling = 1.0
    meta_path = os.path.join(actor, "lora_train_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        r, alpha = meta.get("r"), meta.get("lora_alpha")
        if r and alpha:
            scaling = alpha / r
    print(f"[merge] shard={shard}\n[merge] LoRA scaling(alpha/r)={scaling}  out_dtype={dtype}")

    sd = torch.load(shard, map_location="cpu", mmap=True, weights_only=False)

    PREFIX = "base_model.model."          # PEFT wrapper prefix
    merged, n_merged = {}, 0
    for k, v in sd.items():
        if k.endswith(".lora_A.default.weight") or k.endswith(".lora_B.default.weight"):
            continue                       # consumed together with the base_layer below
        if k.endswith(".base_layer.weight"):
            module = k[: -len(".base_layer.weight")]
            a = sd.get(module + ".lora_A.default.weight")
            b = sd.get(module + ".lora_B.default.weight")
            w = v.to(torch.float32)
            if a is not None and b is not None:
                w = w + scaling * (b.to(torch.float32) @ a.to(torch.float32))
                n_merged += 1
            merged[module[len(PREFIX):] + ".weight"] = w.to(dtype)
        elif k.endswith(".base_layer.bias"):
            merged[k[len(PREFIX):].replace(".base_layer.bias", ".bias")] = v.to(dtype)
        else:                              # embed_tokens / norms / lm_head
            merged[k[len(PREFIX):]] = v.to(dtype)
    print(f"[merge] merged LoRA into {n_merged} linear layers, total {len(merged)} tensors")

    # Build on CPU (not meta) so non-persistent buffers (rotary inv_freq) are initialized.
    config = AutoConfig.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_config(config)
    missing, unexpected = model.load_state_dict(merged, strict=False)
    miss = [m for m in missing if "lm_head" not in m]   # lm_head missing is fine when tied
    if miss:
        print(f"[merge] WARN missing keys: {miss[:8]} (+{max(0, len(miss) - 8)})")
    if unexpected:
        print(f"[merge] WARN unexpected keys: {unexpected[:8]}")
    model.tie_weights()
    model = model.to(dtype)

    os.makedirs(out_dir, exist_ok=True)
    print(f"[merge] saving HF model -> {out_dir}")
    model.save_pretrained(out_dir)
    for fn in _TOK_FILES:
        src = os.path.join(hf_dir, fn)
        if not os.path.exists(src):
            continue
        dst = os.path.join(out_dir, fn)
        if fn == "tokenizer_config.json":
            _copy_clean_tokenizer_config(src, dst)
        else:
            shutil.copy2(src, dst)
    print("[merge] done. directory contents:")
    for f in sorted(os.listdir(out_dir)):
        print("   ", f)


if __name__ == "__main__":
    merge(CKPT_DIR, OUT_DIR, getattr(torch, DTYPE))
