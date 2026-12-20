"""FastAPI entry point.

Run:  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from . import __version__, hardware
from .config import get_settings
from .jobs import JobQueue, QueueFullError
from .models import ModelManager, ModelRegistry
from .editors import EditParams
from .pipeline import Pipeline
from .planner import build_planner
from .schemas import JobInfo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("image-optimizer")

ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff"}


def build_runtime(settings):
    """Everything the server (and scripts/edit.py) needs, wired from settings."""
    settings.prepare()
    hw = hardware.detect(settings.device)
    budget = settings.vram_budget_mb
    if budget is None:
        budget = max(0, hw.vram_total_mb - settings.vram_reserve_mb)
    registry = ModelRegistry.from_yaml(settings.models_yaml)
    manager = ModelManager(registry, device=hw.device, budget_mb=budget,
                           loader_kwargs={"ollama_url": settings.ollama_url})
    planner = build_planner(settings, registry, manager)
    edit_params = EditParams(steps=settings.edit_steps, guidance=settings.edit_guidance,
                             seed=settings.edit_seed, max_area=settings.edit_max_side ** 2)
    pipeline = Pipeline(manager, planner, settings.editor_model, edit_params)
    return hw, budget, registry, manager, planner, pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    hw, budget, registry, manager, planner, pipeline = build_runtime(settings)
    queue = JobQueue(pipeline, settings.jobs_dir, settings.max_queue)
    queue.start()
    app.state.settings, app.state.hw, app.state.registry = settings, hw, registry
    app.state.manager, app.state.queue, app.state.planner = manager, queue, planner
    log.info("device=%s gpu=%s vram_budget=%d MB planner=%s editor=%s", hw.device, hw.gpu_name,
             budget, type(planner).__name__, settings.editor_model)
    try:
        yield
    finally:
        await queue.stop()
        await manager.unload_all()


app = FastAPI(title="image-optimizer", version=__version__, lifespan=lifespan)


@app.get("/health")
async def health():
    s = app.state
    planner_status = None
    if hasattr(s.planner, "health"):
        planner_status = await s.planner.health()
    return {
        "status": "ok",
        "version": __version__,
        "hardware": s.hw.to_dict(),
        "vram_free_mb_now": hardware.free_vram_mb(),
        "models": s.manager.status(),
        "queue": {"pending": len(s.queue._pending), "running": s.queue.current},
        "planner": planner_status or {"backend": type(s.planner).__name__},
        "offline": s.settings.offline,
    }


@app.get("/models")
async def list_models():
    s = app.state
    return [
        {**spec.model_dump(), "resident_mb": spec.resident_mb,
         "downloaded": spec.is_downloaded(), "loaded": s.manager.is_loaded(spec.id)}
        for spec in s.registry.all()
    ]


@app.post("/jobs", response_model=JobInfo, status_code=202)
async def create_job(image: UploadFile = File(...), prompt: str = Form(...)):
    s = app.state
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(422, "prompt must not be empty")
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported content type {image.content_type}")
    limit = s.settings.max_upload_mb * 2**20
    data = await image.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"image larger than {s.settings.max_upload_mb} MB")
    try:
        job = await s.queue.submit(data, image.filename or "input", prompt)
    except QueueFullError as e:
        raise HTTPException(429, str(e)) from e
    return s.queue.info(job)


@app.get("/jobs", response_model=list[JobInfo])
async def list_jobs():
    return app.state.queue.list()


def _job_or_404(job_id: str):
    job = app.state.queue.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@app.get("/jobs/{job_id}", response_model=JobInfo)
async def get_job(job_id: str):
    return app.state.queue.info(_job_or_404(job_id))


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    _job_or_404(job_id)
    return {"cancelled": await app.state.queue.cancel(job_id)}


@app.get("/jobs/{job_id}/output")
async def get_output(job_id: str):
    job = _job_or_404(job_id)
    if job.output_path is None or not job.output_path.exists():
        raise HTTPException(409, f"job is {job.info.status.value}; no output yet")
    return FileResponse(job.output_path, filename=f"{job_id}{job.output_path.suffix}")


@app.websocket("/jobs/{job_id}/ws")
async def job_progress(ws: WebSocket, job_id: str):
    await ws.accept()
    queue = app.state.queue
    job = queue.get(job_id)
    if job is None:
        await ws.send_json({"error": "job not found"})
        await ws.close(code=4404)
        return
    q = queue.subscribe(job)
    try:
        while True:
            ev = await q.get()
            if ev is None:
                break
            await ws.send_text(ev.model_dump_json())
        await ws.close()
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    finally:
        queue.unsubscribe(job, q)
