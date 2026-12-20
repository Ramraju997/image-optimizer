"""Download model weights into the app's Hugging Face cache (data/hf by default).

    python scripts/download_models.py                # default editor
    python scripts/download_models.py flux-kontext-q4

This is the only step that needs the internet. Gated repos (FLUX.1-Kontext-dev)
need the license accepted on huggingface.co and `hf auth login` first.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402

settings = Settings()
hf_home = settings.hf_home or (settings.data_dir / "hf")
hf_home.mkdir(parents=True, exist_ok=True)

# `hf auth login` saves the token under the DEFAULT HF home, but we repoint
# HF_HOME at the project cache below — so capture the login token first and
# pass it on via HF_TOKEN, otherwise downloads of gated repos run anonymous.
if "HF_TOKEN" not in os.environ:
    for tok in (Path(os.environ.get("HF_TOKEN_PATH", "")),
                Path.home() / ".cache" / "huggingface" / "token",
                hf_home / "token"):
        if tok and tok.is_file() and tok.read_text().strip():
            os.environ["HF_TOKEN"] = tok.read_text().strip()
            break

os.environ["HF_HOME"] = str(hf_home)  # same cache the server reads
os.environ.pop("HF_HUB_OFFLINE", None)

from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402
from huggingface_hub.errors import GatedRepoError  # noqa: E402

from app.models.registry import ModelRegistry  # noqa: E402

PIPELINE_PARTS = ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
                  "text_encoder/*", "text_encoder_2/*", "vae/*", "transformer/config.json"]


def download(model_id: str, registry: ModelRegistry) -> None:
    spec = registry.get(model_id)
    extra = spec.model_extra or {}
    print(f"\n== {spec.id} ({spec.backend}) ==")
    if spec.backend == "ollama":
        print(f"   run: ollama pull {spec.source}")
        return
    if spec.backend != "diffusers":
        print("   loader not implemented yet; skipping")
        return
    patterns = list(PIPELINE_PARTS)
    if not extra.get("gguf_file"):
        patterns.append("transformer/*")  # full-precision transformer (~24 GB)
    try:
        path = snapshot_download(spec.source, allow_patterns=patterns)
        print(f"   pipeline parts -> {path}")
        if extra.get("gguf_file"):
            p = hf_hub_download(extra["gguf_repo"], extra["gguf_file"])
            print(f"   transformer GGUF -> {p}")
    except GatedRepoError:
        sys.exit(f"\n'{spec.source}' is gated. Open https://huggingface.co/{spec.source}, "
                 "accept the license, run `hf auth login`, then try again.")


def main() -> None:
    registry = ModelRegistry.from_yaml(settings.models_yaml)
    ids = sys.argv[1:] or [settings.editor_model, settings.planner_model]
    for mid in ids:
        if mid:
            download(mid, registry)
    print(f"\nDone. Cache: {hf_home}")


if __name__ == "__main__":
    main()
