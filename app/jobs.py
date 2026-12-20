"""Single-GPU asyncio job queue.

One worker task pulls jobs FIFO, so only one pipeline touches the GPU at a time.
Each job keeps an event history; WebSocket subscribers get the history replayed
first and then live events, so a client that connects late misses nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import STAGE_WEIGHTS, Pipeline, PipelineContext, StageError
from .schemas import JobInfo, JobStatus, ProgressEvent, Stage, utcnow

log = logging.getLogger(__name__)

_STAGE_ORDER = list(STAGE_WEIGHTS)
_STAGE_START = {s: sum(STAGE_WEIGHTS[x] for x in _STAGE_ORDER[:i]) for i, s in enumerate(_STAGE_ORDER)}


class QueueFullError(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    prompt: str
    input_path: Path
    work_dir: Path
    info: JobInfo
    events: list[ProgressEvent] = field(default_factory=list)
    subscribers: set[asyncio.Queue] = field(default_factory=set)
    output_path: Path | None = None
    cancel_requested: bool = False

    @property
    def done(self) -> bool:
        return self.info.status in (JobStatus.succeeded, JobStatus.failed, JobStatus.cancelled)


class JobCancelled(Exception):
    pass


class JobQueue:
    def __init__(self, pipeline: Pipeline, jobs_dir: Path, max_queue: int = 32):
        self.pipeline = pipeline
        self.jobs_dir = jobs_dir
        self.max_queue = max_queue
        self.jobs: dict[str, Job] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._pending: list[str] = []  # for queue_position
        self._worker: asyncio.Task | None = None
        self.current: str | None = None

    # ---- lifecycle --------------------------------------------------------
    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run(), name="job-worker")

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    # ---- submit / query ---------------------------------------------------
    async def submit(self, image_bytes: bytes, filename: str, prompt: str) -> Job:
        if len(self._pending) >= self.max_queue:
            raise QueueFullError(f"queue is full ({self.max_queue} jobs)")
        job_id = uuid.uuid4().hex[:12]
        work = self.jobs_dir / job_id
        work.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename or "input").suffix.lower()[:8] or ".img"
        input_path = work / f"input{suffix}"
        input_path.write_bytes(image_bytes)
        info = JobInfo(id=job_id, status=JobStatus.queued, prompt=prompt, created_at=utcnow())
        job = Job(job_id, prompt, input_path, work, info)
        self.jobs[job_id] = job
        self._pending.append(job_id)
        await self._queue.put(job_id)
        await self._emit(job, ProgressEvent(job_id=job_id, status=JobStatus.queued,
                                            message="queued"))
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def info(self, job: Job) -> JobInfo:
        i = job.info.model_copy()
        i.queue_position = self._pending.index(job.id) if job.id in self._pending else None
        return i

    def list(self) -> list[JobInfo]:
        return [self.info(j) for j in sorted(self.jobs.values(),
                                             key=lambda j: j.info.created_at, reverse=True)]

    async def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if not job or job.done:
            return False
        job.cancel_requested = True
        if job_id in self._pending:  # not started: finish immediately
            self._pending.remove(job_id)
            await self._finish(job, JobStatus.cancelled, "cancelled before start")
        return True

    # ---- pub/sub ----------------------------------------------------------
    def subscribe(self, job: Job) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        for ev in job.events:
            q.put_nowait(ev)
        if job.done:
            q.put_nowait(None)  # sentinel: stream ends
        else:
            job.subscribers.add(q)
        return q

    def unsubscribe(self, job: Job, q: asyncio.Queue) -> None:
        job.subscribers.discard(q)

    async def _emit(self, job: Job, ev: ProgressEvent) -> None:
        job.events.append(ev)
        for q in list(job.subscribers):
            q.put_nowait(ev)

    # ---- worker -----------------------------------------------------------
    async def _run(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                job = self.jobs.get(job_id)
                if job is None or job.done:
                    continue
                if job_id in self._pending:
                    self._pending.remove(job_id)
                await self._execute(job)
            except Exception:  # never let the worker die
                log.exception("worker crashed on job %s", job_id)
            finally:
                self.current = None
                self._queue.task_done()

    async def _execute(self, job: Job) -> None:
        self.current = job.id
        job.info.status = JobStatus.running
        job.info.started_at = utcnow()

        async def progress(stage: Stage, frac: float, msg: str, data: dict | None) -> None:
            if job.cancel_requested:
                raise JobCancelled()
            overall = min(1.0, _STAGE_START[stage] + STAGE_WEIGHTS[stage] * frac)
            job.info.stage, job.info.progress = stage, round(overall, 4)
            if ctx.plan is not None and job.info.plan is None:
                job.info.plan = ctx.plan
            await self._emit(job, ProgressEvent(job_id=job.id, status=JobStatus.running,
                                                stage=stage, progress=overall, message=msg,
                                                data=data))

        ctx = PipelineContext(job_id=job.id, work_dir=job.work_dir,
                              input_path=job.input_path, prompt=job.prompt)
        try:
            await self.pipeline.run(ctx, progress)
        except JobCancelled:
            await self._finish(job, JobStatus.cancelled, "cancelled", ctx)
            return
        except StageError as e:
            await self._finish(job, JobStatus.failed, str(e), ctx)
            return
        except Exception as e:
            log.exception("job %s failed", job.id)
            await self._finish(job, JobStatus.failed, f"internal error: {e}", ctx)
            return
        job.output_path = ctx.output_path
        job.info.output_url = f"/jobs/{job.id}/output"
        job.info.progress = 1.0
        await self._finish(job, JobStatus.succeeded, "done", ctx)

    async def _finish(self, job: Job, status: JobStatus, message: str,
                      ctx: PipelineContext | None = None) -> None:
        job.info.status = status
        job.info.finished_at = utcnow()
        if status == JobStatus.failed:
            job.info.error = message
        if ctx is not None:
            if ctx.plan is not None:
                job.info.plan = ctx.plan
            job.info.report = ctx.report
            (job.work_dir / "report.json").write_text(
                json.dumps(ctx.report, indent=2, default=str), encoding="utf-8")
        await self._emit(job, ProgressEvent(job_id=job.id, status=status, stage=job.info.stage,
                                            progress=job.info.progress, message=message,
                                            data={"output_url": job.info.output_url}
                                            if status == JobStatus.succeeded else None))
        for q in list(job.subscribers):
            q.put_nowait(None)
        job.subscribers.clear()
