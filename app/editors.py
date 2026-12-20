"""Instruction-based editing with FLUX Kontext (or any diffusers pipeline that
takes `image=` + `prompt=`).

One operation = one editor pass. The pass runs in a worker thread; per-step
progress is reported back to the event loop.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from PIL import Image, ImageEnhance

from .schemas import EditOperation, OpType

log = logging.getLogger(__name__)

# Kontext responds best to explicit "keep X" clauses.
IDENTITY_CLAUSE = ("Keep the person's face, facial features, skin tone, hairstyle, expression "
                   "and pose exactly the same.")
COMPOSITION_CLAUSE = "Keep the camera angle, framing and lighting unchanged."


@dataclass
class EditParams:
    steps: int = 28
    guidance: float = 2.5
    seed: int = 0
    max_area: int = 1024 * 1024


def build_prompt(op: EditOperation) -> str:
    parts = [op.instruction.strip().rstrip(".") + "."]
    if op.op == OpType.remove_object and op.target.label:
        parts.append(f"Fill the area where the {op.target.label} were with a natural, "
                     "seamless continuation of the background.")
    if op.preserve_identity:
        parts.append(IDENTITY_CLAUSE)
    if op.op not in (OpType.restyle, OpType.relight):
        parts.append(COMPOSITION_CLAUSE)
    return " ".join(parts)


StepFn = Callable[[int, int], Awaitable[None]]


def _run_sync(handle: Any, image: Image.Image, prompt: str, p: EditParams,
              on_step: Callable[[int, int], None]) -> Image.Image:
    if isinstance(handle, dict):  # stub backend: deterministic stand-in for tests
        for i in range(p.steps):
            on_step(i + 1, p.steps)
        return ImageEnhance.Brightness(image).enhance(0.9)

    import torch  # noqa: PLC0415

    def cb(pipe, step, timestep, kwargs):  # diffusers callback_on_step_end
        on_step(step + 1, p.steps)
        return kwargs

    gen = torch.Generator("cpu").manual_seed(p.seed)
    with torch.inference_mode():
        out = handle(image=image, prompt=prompt, guidance_scale=p.guidance,
                     num_inference_steps=p.steps, generator=gen, max_area=p.max_area,
                     callback_on_step_end=cb)
    return out.images[0]


async def run_edit(handle: Any, image: Image.Image, prompt: str, params: EditParams,
                   on_step: StepFn | None = None) -> Image.Image:
    loop = asyncio.get_running_loop()

    def step_threadsafe(i: int, n: int) -> None:
        if on_step:
            asyncio.run_coroutine_threadsafe(on_step(i, n), loop)

    result = await asyncio.to_thread(_run_sync, handle, image, prompt, params, step_threadsafe)
    result = result.convert("RGB")
    if result.size != image.size:  # Kontext works at ~1 MP; map back onto the original grid
        result = result.resize(image.size, Image.Resampling.LANCZOS)
    return result
