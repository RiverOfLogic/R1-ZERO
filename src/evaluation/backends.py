"""Generation backends. Each returns a uniform list of (text, gen_token_len, truncated)
triples so the scoring in core.py is identical across backends. `truncated` means the
generation hit the length cap without emitting EOS. Neither backend merges a LoRA checkpoint
-- `cfg.model_path` must already be a standard HF model.
"""


def generate_vllm(cfg, messages):
    """Generate with vLLM (GPU). Uses the model's chat template via llm.chat."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=cfg.model_path, dtype=cfg.dtype)
    sp = SamplingParams(
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_tokens=cfg.max_new_tokens,
        repetition_penalty=cfg.repetition_penalty,
    )
    outs = llm.chat(messages, sp)                      # vLLM prints its own progress bar
    return [
        (o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason == "length")
        for o in outs
    ]


def generate_transformers(cfg, messages):
    """Generate with HuggingFace transformers (GPU or CPU), batched with left padding."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = cfg.device
    # bf16/fp16 on CPU is slow or unsupported for some ops -> use float32 on CPU.
    dtype = torch.float32 if device == "cpu" else getattr(torch, cfg.dtype)

    print(f"[transformers] loading {cfg.model_path} ({dtype} / {device}) ...")
    tok = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    eos_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path, dtype=dtype, trust_remote_code=True
    ).to(device).eval()

    prompts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages
    ]

    pairs = []
    bar = tqdm(total=len(prompts), desc="eval", unit="ex")
    for start in range(0, len(prompts), cfg.batch_size):
        batch = prompts[start:start + cfg.batch_size]
        inputs = tok(batch, return_tensors="pt", padding=True).to(device)
        in_len = inputs["input_ids"].shape[1]
        sampling = cfg.temperature > 0
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=sampling,
                temperature=cfg.temperature if sampling else None,
                top_p=cfg.top_p if sampling else None,
                repetition_penalty=cfg.repetition_penalty,
                pad_token_id=eos_id,
            )
        gen = out[:, in_len:]
        for row in gen:
            eos_pos = (row == eos_id).nonzero()
            truncated = len(eos_pos) == 0                              # no EOS => hit the cap
            glen = int(eos_pos[0]) if not truncated else row.shape[0]  # length up to first EOS
            text = tok.decode(row[:glen], skip_special_tokens=True)
            pairs.append((text, glen, truncated))
        bar.update(len(batch))
    bar.close()
    return pairs


def generate(cfg, messages):
    """Dispatch to the configured backend."""
    if cfg.backend == "vllm":
        return generate_vllm(cfg, messages)
    if cfg.backend == "transformers":
        return generate_transformers(cfg, messages)
    raise ValueError(f"unknown backend: {cfg.backend!r} (use 'vllm' or 'transformers')")
