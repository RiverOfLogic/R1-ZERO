"""Download the base model into the shared models/ directory (see src/paths.py)."""
from huggingface_hub import snapshot_download

from paths import BASE_MODEL, MODEL_NAME

snapshot_download(
    repo_id=f"Qwen/{MODEL_NAME}",
    local_dir=BASE_MODEL,
)
print(f"model downloaded to {BASE_MODEL}")
