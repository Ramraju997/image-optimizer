"""Backend loaders: ModelSpec -> LoadedModel.

Heavy libraries (torch, diffusers, sam2, insightface ...) are imported inside
each loader, so the server starts and the stub pipeline runs without them.
Every loader returns a LoadedModel with an `unload()` that releases memory;
the ModelManager calls it on eviction.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from ..hardware import empty_cuda_cache
from .registry import ModelSpec

log = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    pass


@dataclass
class LoadedModel:
    spec: ModelSpec
    handle: Any
    device: str
    vram_mb: int  # what the manager accounts against the budget
    _unload: Callable[[], None] | None = field(default=None, repr=False)

    def unload(self) -> None:
        try:
            if self._unload:
                self._unload()
        finally:
            self.handle = None
            gc.collect()
            empty_cuda_cache()


# --------------------------------------------------------------------------- #
def _load_stub(spec: ModelSpec, device: str, **_: Any) -> LoadedModel:
    return LoadedModel(spec, handle={"id": spec.id}, device=device, vram_mb=spec.vram_mb)


def _load_ollama(spec: ModelSpec, device: str, *, ollama_url: str = "", **_: Any) -> LoadedModel:
    """Ollama owns the weights; we only tell it to load/unload via keep_alive."""
    base = ollama_url.rstrip("/")

    def unload() -> None:
        try:
            httpx.post(f"{base}/api/generate",
                       json={"model": spec.source, "keep_alive": 0}, timeout=10)
        except httpx.HTTPError as e:  # server gone: nothing to free
            log.debug("ollama unload of %s failed: %s", spec.source, e)

    # Charged against our budget because it shares the same GPU.
    return LoadedModel(spec, handle={"url": base, "model": spec.source}, device="external",
                       vram_mb=spec.vram_mb, _unload=unload)


def _load_llamacpp(spec: ModelSpec, device: str, **_: Any) -> LoadedModel:
    # llama-server is a separate long-running process; nothing to load here.
    return LoadedModel(spec, handle={"url": spec.source.rstrip("/")}, device="external",
                       vram_mb=spec.vram_mb)


def _torch_dtype(name: str | None):
    import torch  # noqa: PLC0415

    return {"bfloat16": torch.bfloat16, "float16": torch.float16,
            "float32": torch.float32, None: torch.float16}[name]


def _load_diffusers(spec: ModelSpec, device: str, **_: Any) -> LoadedModel:
    try:
        import diffusers  # noqa: PLC0415
    except ImportError as e:
        raise ModelLoadError("diffusers is not installed (see requirements.txt ML stack)") from e
    cls = getattr(diffusers, spec.pipeline_class or "DiffusionPipeline", None)
    if cls is None:
        raise ModelLoadError(f"diffusers has no {spec.pipeline_class}; upgrade diffusers")
    pipe = cls.from_pretrained(spec.source, torch_dtype=_torch_dtype(spec.dtype),
                               local_files_only=True)
    if device == "cuda":
        if spec.offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif spec.offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    charged = spec.resident_mb if device == "cuda" else 0
    return LoadedModel(spec, pipe, device, charged, _unload=lambda: pipe.to("cpu"))


def _not_yet(spec: ModelSpec, device: str, **_: Any) -> LoadedModel:
    raise ModelLoadError(f"backend '{spec.backend}' is not implemented yet (Phase 3)")


LOADERS: dict[str, Callable[..., LoadedModel]] = {
    "stub": _load_stub,
    "ollama": _load_ollama,
    "llamacpp": _load_llamacpp,
    "diffusers": _load_diffusers,
    "transformers": _not_yet,
    "sam2": _not_yet,
    "insightface": _not_yet,
    "adapter": _not_yet,
    "lpips": _not_yet,
    "realesrgan": _not_yet,
}


def load(spec: ModelSpec, device: str, **kwargs: Any) -> LoadedModel:
    loader = LOADERS.get(spec.backend)
    if loader is None:
        raise ModelLoadError(f"no loader for backend '{spec.backend}'")
    log.info("loading %s (%s, ~%d MB) on %s", spec.id, spec.backend, spec.vram_mb, device)
    return loader(spec, device, **kwargs)
