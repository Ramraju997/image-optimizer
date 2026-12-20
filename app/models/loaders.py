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
    # Receives the handle; must not close over it, or the weights never get freed.
    _unload: Callable[[Any], None] | None = field(default=None, repr=False)

    def unload(self) -> None:
        try:
            if self._unload and self.handle is not None:
                self._unload(self.handle)
        except Exception as e:  # never block eviction
            log.warning("unload of %s raised: %s", self.spec.id, e)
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

    def unload(_handle: Any) -> None:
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
            "float32": torch.float32, None: torch.bfloat16}[name]


def _release_pipe(pipe: Any) -> None:
    # Offload hooks keep references to every module; drop them before gc.
    if hasattr(pipe, "remove_all_hooks"):
        pipe.remove_all_hooks()


def _load_diffusers(spec: ModelSpec, device: str, **_: Any) -> LoadedModel:
    """Plain diffusers pipeline, or (if `gguf_file` is set) a pipeline whose
    transformer comes from a GGUF checkpoint and whose T5 is loaded in 4-bit —
    the setup that fits FLUX Kontext on an 8 GB GPU."""
    try:
        import diffusers  # noqa: PLC0415
        import torch  # noqa: PLC0415
    except ImportError as e:
        raise ModelLoadError(
            "the GPU stack is not installed — see 'Editing on your GPU' in README.md") from e
    cls = getattr(diffusers, spec.pipeline_class or "DiffusionPipeline", None)
    if cls is None:
        raise ModelLoadError(f"diffusers has no {spec.pipeline_class}; upgrade diffusers")
    dtype = _torch_dtype(spec.dtype)
    extra = spec.model_extra or {}
    components: dict[str, Any] = {}
    try:
        if extra.get("gguf_file"):
            from diffusers import FluxTransformer2DModel, GGUFQuantizationConfig  # noqa: PLC0415
            from huggingface_hub import hf_hub_download  # noqa: PLC0415

            gguf_path = hf_hub_download(extra["gguf_repo"], extra["gguf_file"],
                                        local_files_only=True)
            # The GGUF has no config: pass the original one or diffusers guesses
            # in_channels=128 and the latent reshape fails.
            components["transformer"] = FluxTransformer2DModel.from_single_file(
                gguf_path, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
                torch_dtype=dtype, config=spec.source, subfolder="transformer",
                local_files_only=True)
        if extra.get("text_encoder_4bit"):
            from transformers import BitsAndBytesConfig, T5EncoderModel  # noqa: PLC0415

            components["text_encoder_2"] = T5EncoderModel.from_pretrained(
                spec.source, subfolder="text_encoder_2", torch_dtype=dtype,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype),
                local_files_only=True)
        pipe = cls.from_pretrained(spec.source, torch_dtype=dtype, local_files_only=True,
                                   **components)
    except (OSError, EnvironmentError) as e:
        raise ModelLoadError(f"weights for '{spec.id}' are not downloaded yet — run "
                             f"python scripts/download_models.py {spec.id}  ({e})") from e
    if device == "cuda":
        if spec.offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        elif spec.offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
    elif not torch.cuda.is_available():
        log.warning("no CUDA GPU: %s will run on CPU and be extremely slow", spec.id)
    charged = spec.resident_mb if device == "cuda" else 0
    return LoadedModel(spec, pipe, device, charged, _unload=_release_pipe)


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
