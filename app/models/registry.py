"""Reads models.yaml into typed specs and answers 'which model for role X?'."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Role = Literal[
    "planner", "segmenter", "face_parser", "landmarks", "editor",
    "identity", "verifier", "upscaler", "test",
]
Backend = Literal[
    "ollama", "llamacpp", "diffusers", "transformers", "sam2", "insightface",
    "adapter", "lpips", "realesrgan", "stub",
]


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow")  # backend-specific keys pass through

    id: str
    role: Role
    backend: Backend
    source: str
    vram_mb: int = Field(0, ge=0)
    enabled: bool = True
    default: bool = False
    dtype: str | None = None
    offload: Literal["none", "model", "sequential"] = "none"
    pipeline_class: str | None = None
    base: str | None = None
    weights: str | None = None
    notes: str | None = None

    @property
    def external(self) -> bool:
        """VRAM owned by another process (Ollama / llama-server)."""
        return self.backend in ("ollama", "llamacpp")

    @property
    def resident_mb(self) -> int:
        """VRAM actually held while loaded, after CPU offload."""
        if self.backend == "diffusers" and self.offload == "sequential":
            return min(self.vram_mb, 3000)
        if self.backend == "diffusers" and self.offload == "model":
            return min(self.vram_mb, max(4000, self.vram_mb // 2))
        return self.vram_mb

    def is_downloaded(self, hf_home: Path | None = None) -> bool | None:
        """Best-effort check. None = can't tell from here (e.g. Ollama)."""
        if self.backend in ("stub",):
            return True
        if self.external:
            return None
        p = Path(self.source)
        if p.exists():
            return True
        if "/" in self.source:  # HF repo id
            root = hf_home or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
            cache = root / "hub" / ("models--" + self.source.replace("/", "--"))
            return cache.exists() and any((cache / "snapshots").glob("*"))
        return None


class ModelRegistry:
    def __init__(self, specs: list[ModelSpec]):
        ids = [s.id for s in specs]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate model ids in registry: {sorted(dupes)}")
        self._specs = {s.id: s for s in specs}

    @classmethod
    def from_yaml(cls, path: Path) -> "ModelRegistry":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls([ModelSpec(**m) for m in raw.get("models", [])])

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self._specs[model_id]
        except KeyError:
            raise KeyError(f"unknown model id '{model_id}'") from None

    def all(self) -> list[ModelSpec]:
        return list(self._specs.values())

    def by_role(self, role: str, enabled_only: bool = True) -> list[ModelSpec]:
        return [s for s in self._specs.values()
                if s.role == role and (s.enabled or not enabled_only)]

    def default_for(self, role: str) -> ModelSpec | None:
        candidates = self.by_role(role)
        for s in candidates:
            if s.default:
                return s
        return candidates[0] if candidates else None
