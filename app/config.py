"""Application settings.

Every field can be overridden with an environment variable prefixed with
IMGOPT_ (e.g. IMGOPT_PLANNER_MODEL=qwen3-vl-4b) or in a .env file at the repo root.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal


from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="IMGOPT_", env_file=ROOT_DIR / ".env", extra="ignore"
    )

    # --- Server ---
    host: str = "127.0.0.1"
    port: int = 8000

    # --- Paths ---
    data_dir: Path = ROOT_DIR / "data"
    models_yaml: Path = ROOT_DIR / "models.yaml"
    hf_home: Path | None = None  # defaults to data_dir/hf

    # --- Hardware / model manager ---
    device: Literal["auto", "cuda", "cpu"] = "auto"
    vram_budget_mb: int | None = None  # None = detected total minus reserve
    vram_reserve_mb: int = 768  # headroom for activations / the desktop

    # --- Offline ---
    offline: bool = True  # forbid HF network access at runtime

    # --- Planner (Phase 2) ---
    planner_backend: Literal["ollama", "llamacpp", "heuristic"] = "ollama"
    planner_model: str = "qwen3-vl-8b"  # id in models.yaml
    ollama_url: str = "http://127.0.0.1:11434"
    llamacpp_url: str = "http://127.0.0.1:8080"
    planner_timeout_s: float = 180.0
    planner_max_attempts: int = 3
    planner_image_max_side: int = 1024  # downscale before sending to the VLM
    planner_fallback_heuristic: bool = True  # if the VLM is unreachable

    # --- Editor (Phase 4) ---
    editor_model: str | None = "flux-kontext-q4"  # id in models.yaml
    edit_steps: int = 28
    edit_guidance: float = 2.5
    edit_seed: int = 0
    edit_max_side: int = 1024  # Kontext works at ~1 MP

    # --- Jobs ---
    max_upload_mb: int = 40
    max_queue: int = 32

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    def prepare(self) -> None:
        """Create folders and set env vars that libraries read at import time."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        hf_home = self.hf_home or (self.data_dir / "hf")
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_home))
        # Hub kernels are an optional speed-up fetched from the Hub at load time;
        # they break offline runs and are mostly Linux-only, so stay on PyTorch.
        os.environ.setdefault("USE_HUB_KERNELS", "OFF")
        if self.offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


@lru_cache
def get_settings() -> Settings:
    return Settings()
