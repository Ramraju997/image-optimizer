"""Deterministic edit pipeline.

    ingest -> plan -> ground -> edit -> verify -> finalize

Phase 1: every stage runs end to end with cheap stand-ins so the API, queue,
progress events and file handling can be exercised without GPU models:
  * plan      heuristic keyword planner (replaced by the VLM in Phase 2)
  * ground    full-frame masks
  * edit      PIL for `global_adjust`; FLUX Kontext (GGUF) for every other op
  * verify    pixel-difference checks instead of ArcFace / LPIPS / VLM critique
  * finalize  feathered masked composite + Lanczos upscale
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Protocol

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .editors import EditParams, build_prompt, run_edit
from .models.manager import ModelManager
from .schemas import (
    EditOperation, EditPlan, GlobalAdjustments, OpType, Stage, Target, TargetKind,
)

log = logging.getLogger(__name__)

# Share of overall progress each stage represents.
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.ingest: 0.05, Stage.plan: 0.20, Stage.ground: 0.15,
    Stage.edit: 0.40, Stage.verify: 0.10, Stage.finalize: 0.10,
}
MAX_INPUT_SIDE = 4096


class StageError(RuntimeError):
    def __init__(self, stage: Stage, message: str):
        super().__init__(f"[{stage.value}] {message}")
        self.stage = stage


# (stage, fraction_of_stage_done 0..1, message, extra data)
ProgressFn = Callable[[Stage, float, str, dict | None], Awaitable[None]]


class Planner(Protocol):
    async def plan(self, image: Image.Image, prompt: str) -> tuple[EditPlan, dict]: ...


@dataclass
class PipelineContext:
    job_id: str
    work_dir: Path
    input_path: Path
    prompt: str
    original: Image.Image | None = None
    plan: EditPlan | None = None
    masks: list[Image.Image] = field(default_factory=list)  # one "L" mask per operation
    edited: Image.Image | None = None
    output_path: Path | None = None
    report: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Phase-1 heuristic planner (also the offline fallback in Phase 2)
# --------------------------------------------------------------------------- #
_ADJ_WORDS: dict[str, tuple[str, float]] = {
    r"\b(brighter|brighten|lighten|too dark|underexposed)\b": ("exposure", 0.35),
    r"\b(darker|darken|too bright|overexposed)\b": ("exposure", -0.3),
    r"\b(more contrast|punchier|pop)\b": ("contrast", 0.3),
    r"\b(less contrast|flatter|softer)\b": ("contrast", -0.25),
    r"\b(vivid|vibrant|more colou?r|saturate)\b": ("saturation", 0.35),
    r"\b(desaturate|muted|less colou?r)\b": ("saturation", -0.35),
    r"\b(black and white|b&w|grayscale|greyscale|monochrome)\b": ("saturation", -1.0),
    r"\b(warmer|warm up|golden)\b": ("temperature", 0.35),
    r"\b(cooler|cool down|colder)\b": ("temperature", -0.35),
    r"\b(sharpen|sharper|crisper)\b": ("sharpness", 0.5),
}


class HeuristicPlanner:
    """Keyword planner. Only knows global adjustments; everything else becomes
    a whole-image local_edit for the diffusion editor."""

    async def plan(self, image: Image.Image, prompt: str) -> tuple[EditPlan, dict]:
        text = prompt.lower()
        adj: dict[str, float] = {}
        for pattern, (key, val) in _ADJ_WORDS.items():
            if re.search(pattern, text):
                adj[key] = max(-1.0, min(1.0, adj.get(key, 0.0) + val))
        if adj:
            op = EditOperation(op=OpType.global_adjust, target=Target(kind=TargetKind.whole_image),
                               instruction=prompt[:400], strength=1.0,
                               adjustments=GlobalAdjustments(**adj))
        else:
            op = EditOperation(op=OpType.local_edit, target=Target(kind=TargetKind.whole_image),
                               instruction=prompt[:400], strength=0.6)
        plan = EditPlan(summary=prompt[:300], operations=[op])
        return plan, {"planner": "heuristic"}


# --------------------------------------------------------------------------- #
# Global adjustments (deterministic, no model)
# --------------------------------------------------------------------------- #
def apply_global_adjust(img: Image.Image, a: GlobalAdjustments, strength: float = 1.0) -> Image.Image:
    s = strength
    out = img
    if a.exposure:
        out = ImageEnhance.Brightness(out).enhance(1.0 + 0.8 * a.exposure * s)
    if a.contrast:
        out = ImageEnhance.Contrast(out).enhance(1.0 + 0.8 * a.contrast * s)
    if a.saturation:
        out = ImageEnhance.Color(out).enhance(max(0.0, 1.0 + a.saturation * s))
    if a.temperature:
        t = a.temperature * s
        arr = np.asarray(out, dtype=np.int16)
        r = np.clip(arr[..., 0] + 30 * t, 0, 255)
        b = np.clip(arr[..., 2] - 30 * t, 0, 255)
        arr = np.stack([r, arr[..., 1], b], axis=-1).astype(np.uint8)
        out = Image.fromarray(arr, "RGB")
    if a.sharpness:
        out = ImageEnhance.Sharpness(out).enhance(1.0 + 1.5 * a.sharpness * s)
    return out


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
class Pipeline:
    def __init__(self, manager: ModelManager, planner: Planner | None = None,
                 editor_model: str | None = None, edit_params: EditParams | None = None):
        self.manager = manager
        self.planner: Planner = planner or HeuristicPlanner()
        self.editor_model = editor_model
        self.edit_params = edit_params or EditParams()

    async def run(self, ctx: PipelineContext, progress: ProgressFn) -> PipelineContext:
        stages = [
            (Stage.ingest, self.ingest), (Stage.plan, self.plan), (Stage.ground, self.ground),
            (Stage.edit, self.edit), (Stage.verify, self.verify), (Stage.finalize, self.finalize),
        ]
        for stage, fn in stages:
            t0 = time.perf_counter()
            await progress(stage, 0.0, f"{stage.value} started", None)
            try:
                await fn(ctx, progress)
            except StageError:
                raise
            except Exception as e:  # wrap so the job reports which stage broke
                log.exception("stage %s failed", stage.value)
                raise StageError(stage, str(e) or type(e).__name__) from e
            ctx.report.setdefault("timings_s", {})[stage.value] = round(time.perf_counter() - t0, 3)
            await progress(stage, 1.0, f"{stage.value} done", None)
            if stage == Stage.plan and ctx.plan and ctx.plan.refused:
                raise StageError(stage, f"request refused: {ctx.plan.refusal_reason}")
        return ctx

    # ---- stages -----------------------------------------------------------
    async def ingest(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        try:
            img = Image.open(ctx.input_path)
            img.load()
        except Exception as e:
            raise StageError(Stage.ingest, f"not a readable image: {e}") from e
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        img = img.convert("RGB")
        if max(img.size) > MAX_INPUT_SIDE:
            img.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.Resampling.LANCZOS)
        ctx.original = img
        img.save(ctx.work_dir / "original.png")
        ctx.report["input"] = {"width": img.width, "height": img.height}

    async def plan(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        assert ctx.original is not None
        plan, meta = await self.planner.plan(ctx.original, ctx.prompt)
        ctx.plan = plan
        ctx.report["planner"] = meta
        (ctx.work_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        await progress(Stage.plan, 1.0, plan.summary, {"plan": plan.model_dump(mode="json")})

    async def ground(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        """Phase 3: SAM 2 (objects/person/background), face parsing (face parts),
        landmarks (face boxes). Phase 1: full-frame mask for every op."""
        assert ctx.original is not None and ctx.plan is not None
        ctx.masks = []
        notes = []
        for i, op in enumerate(ctx.plan.operations):
            mask = Image.new("L", ctx.original.size, 255)
            if op.target.kind != TargetKind.whole_image:
                notes.append(f"op {i}: grounding for '{op.target.kind.value}' not implemented; "
                             "using full frame")
            ctx.masks.append(mask)
            mask.save(ctx.work_dir / f"mask_{i}.png")
        ctx.report["ground"] = {"notes": notes}

    async def edit(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        assert ctx.original is not None and ctx.plan is not None
        current = ctx.original
        applied, prompts = [], []
        n = len(ctx.plan.operations)
        for i, (op, mask) in enumerate(zip(ctx.plan.operations, ctx.masks)):
            if op.op == OpType.global_adjust and op.adjustments:
                edited = apply_global_adjust(current, op.adjustments, op.strength)
            else:
                if not self.editor_model:
                    raise StageError(Stage.edit, f"operation '{op.op.value}' needs an editor "
                                     "model but none is configured (IMGOPT_EDITOR_MODEL)")
                prompt = build_prompt(op)
                prompts.append({"op": i, "prompt": prompt})
                await progress(Stage.edit, i / n, f"operation {i + 1}/{n}: loading editor", None)

                async def on_step(step: int, total: int, _i: int = i) -> None:
                    await progress(Stage.edit, (_i + step / total) / n,
                                   f"operation {_i + 1}/{n}: step {step}/{total}", None)

                async with self.manager.use(self.editor_model) as m:
                    params = EditParams(**{**self.edit_params.__dict__,
                                           "seed": self.edit_params.seed + i})
                    edited = await run_edit(m.handle, current, prompt, params, on_step)
                edited.save(ctx.work_dir / f"edit_{i}.png")
            current = Image.composite(edited, current, mask)
            applied.append(i)
            await progress(Stage.edit, (i + 1) / n, f"operation {i + 1}/{n} done", None)
        ctx.edited = current
        current.save(ctx.work_dir / "edited.png")
        ctx.report["edit"] = {"applied": applied, "editor": self.editor_model,
                              "prompts": prompts}

    async def verify(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        """Phase 3: ArcFace similarity, LPIPS outside masks, VLM critique, retry.
        Phase 1: mean absolute pixel change inside / outside the union mask."""
        assert ctx.original is not None and ctx.edited is not None
        a = np.asarray(ctx.original, dtype=np.float32)
        b = np.asarray(ctx.edited, dtype=np.float32)
        union = np.zeros(a.shape[:2], dtype=bool)
        for m in ctx.masks:
            union |= np.asarray(m) > 127
        diff = np.abs(a - b).mean(axis=-1) / 255.0
        inside = float(diff[union].mean()) if union.any() else 0.0
        outside = float(diff[~union].mean()) if (~union).any() else 0.0
        ctx.report["verify"] = {"mean_change_inside": round(inside, 4),
                                "mean_change_outside": round(outside, 4),
                                "passed": True, "method": "pixel-diff (stub)"}

    async def finalize(self, ctx: PipelineContext, progress: ProgressFn) -> None:
        assert ctx.original is not None and ctx.edited is not None and ctx.plan is not None
        union = Image.new("L", ctx.original.size, 0)
        for m in ctx.masks:
            union = Image.fromarray(np.maximum(np.asarray(union), np.asarray(m)))
        feather = max(1, min(ctx.original.size) // 200)
        soft = union.filter(ImageFilter.GaussianBlur(feather))
        out = Image.composite(ctx.edited, ctx.original, soft)
        # Phase 3: histogram color match of edited region to surroundings.
        spec = ctx.plan.output
        if spec.upscale > 1:  # Phase 3: Real-ESRGAN
            out = out.resize((out.width * spec.upscale, out.height * spec.upscale),
                             Image.Resampling.LANCZOS)
        ext = {"png": "png", "jpeg": "jpg", "webp": "webp"}[spec.format]
        path = ctx.work_dir / f"output.{ext}"
        save_kw = {"quality": 95} if spec.format in ("jpeg", "webp") else {}
        out.save(path, **save_kw)
        ctx.output_path = path
        ctx.report["output"] = {"width": out.width, "height": out.height, "format": spec.format}
