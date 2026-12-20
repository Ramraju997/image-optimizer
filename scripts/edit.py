"""Run one edit from the command line, without starting the server.

    python scripts/edit.py photo.jpg "remove everyone except me and change my t-shirt to a shirt"

Writes <photo>_edited.png next to the input and prints the plan and progress.
The job folder (plan.json, masks, per-op results, report.json) is printed at the end.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.main import build_runtime  # noqa: E402
from app.pipeline import PipelineContext, StageError  # noqa: E402


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("prompt")
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    if not args.image.exists():
        print(f"no such file: {args.image}")
        return 2

    settings = Settings()
    if args.seed is not None:
        settings.edit_seed = args.seed
    if args.steps is not None:
        settings.edit_steps = args.steps
    hw, budget, _, manager, planner, pipeline = build_runtime(settings)
    print(f"device={hw.device} gpu={hw.gpu_name} vram_budget={budget} MB "
          f"editor={settings.editor_model}")

    work = settings.jobs_dir / f"cli-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    src = work / f"input{args.image.suffix.lower()}"
    shutil.copy(args.image, src)
    ctx = PipelineContext(job_id=work.name, work_dir=work, input_path=src, prompt=args.prompt)

    last = {"msg": ""}

    async def progress(stage, frac, msg, data):
        if data and "plan" in data:
            print("\nEditPlan:\n" + json.dumps(data["plan"], indent=2) + "\n")
        line = f"[{stage.value:8}] {msg}"
        if line != last["msg"]:
            print(line, flush=True)
            last["msg"] = line

    try:
        await pipeline.run(ctx, progress)
    except StageError as e:
        print(f"\nFAILED {e}")
        print(f"job folder: {work}")
        return 1
    finally:
        await manager.unload_all()

    out = args.output or args.image.with_name(f"{args.image.stem}_edited{ctx.output_path.suffix}")
    shutil.copy(ctx.output_path, out)
    print(f"\nsaved {out}\njob folder: {work}")
    print("timings:", ctx.report.get("timings_s"))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
