# image-optimizer

Local-first image editing guided by a local vision-language model. You give it an
image and a request ("remove the bin on the left and make it warmer"); a local VLM
(Qwen3-VL via Ollama or llama.cpp) turns that into a schema-validated JSON
**EditPlan**, and a deterministic pipeline carries it out. After models are
downloaded, everything runs offline.

```
            ┌────────┐   ┌──────┐   ┌────────┐   ┌──────┐   ┌────────┐   ┌──────────┐
 image ───► │ ingest │ ► │ plan │ ► │ ground │ ► │ edit │ ► │ verify │ ► │ finalize │ ► output
 + prompt   └────────┘   └──────┘   └────────┘   └──────┘   └────────┘   └──────────┘
                          Qwen3-VL   SAM 2,       FLUX       ArcFace,     masked composite,
                          → EditPlan face parsing, Kontext /  LPIPS, VLM   color match,
                          (JSON)     landmarks    Qwen-Image  critique,    upscale
                                     → masks      -Edit (+PuLID/ retry
                                                  IP-Adapter)
```

A **VRAM-aware model manager** loads models one at a time and evicts the least
recently used one when the next model wouldn't fit. A **single-GPU job queue**
runs one job at a time and streams progress over WebSocket.

## Status

| Phase | What | State |
|---|---|---|
| 1 | API, job queue, model registry/manager, pipeline with stub stages | ✅ |
| 2 | VLM planner (Ollama / llama.cpp, JSON-schema constrained, validate + retry) | ✅ |
| 3 | Grounding (SAM 2, face parsing, landmarks) | — |
| 4 | Editors (FLUX Kontext, Qwen-Image-Edit, PuLID / IP-Adapter) | — |
| 5 | Verification (ArcFace, LPIPS, VLM critique, retry) + finalize (color match, Real-ESRGAN) | — |

Today `global_adjust` operations (exposure, contrast, saturation, temperature,
sharpness) are applied for real; other operations are planned and reported but
passed through until the editors land.

## Quick start (Windows, PowerShell)

Requires Python 3.11+.

```powershell
cd image-optimizer
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive API.

### Planner model

Install [Ollama](https://ollama.com) and pull a Qwen3-VL model:

```powershell
ollama pull qwen3-vl:8b     # ~6 GB; on a 6 GB GPU use qwen3-vl:4b
```

and set `IMGOPT_PLANNER_MODEL=qwen3-vl-4b` if you use the 4B one. If Ollama isn't
running, the server falls back to a simple keyword planner (set
`IMGOPT_PLANNER_FALLBACK_HEURISTIC=false` to make that an error instead).

### How planning works

`app/planner.py` sends the image (downscaled to 1024 px) and your request to the
VLM with the EditPlan JSON schema as a decoding constraint (Ollama `format`,
llama.cpp `response_format`). The reply is validated with pydantic; rules the
grammar can't express (e.g. an `object` target needs a `label`) are checked
there, and on failure the errors are sent back so the model can correct itself
(up to `IMGOPT_PLANNER_MAX_ATTEMPTS`, default 3). The plan used for every job is
saved as `data/jobs/<id>/plan.json` and returned by `GET /jobs/{id}`; the
`report.planner` field shows which planner ran, how many attempts it took, and
the fallback reason if Ollama was unreachable. `GET /health` reports whether the
planner is reachable and whether the model has been pulled.

To use llama.cpp instead, start `llama-server` with the GGUF and its `--mmproj`
file, then set `IMGOPT_PLANNER_BACKEND=llamacpp` and `IMGOPT_LLAMACPP_URL`.

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | hardware, VRAM budget, resident models, queue, planner reachability |
| GET | `/models` | registry entries with `downloaded` / `loaded` flags |
| POST | `/jobs` | multipart: `image` file + `prompt` → job (202) |
| GET | `/jobs` | all jobs, newest first |
| GET | `/jobs/{id}` | status, stage, progress, EditPlan, report |
| DELETE | `/jobs/{id}` | cancel |
| GET | `/jobs/{id}/output` | the result image |
| WS | `/jobs/{id}/ws` | progress events (history replayed, then live) |

```powershell
curl.exe -F "image=@photo.jpg" -F "prompt=make it warmer and brighter" http://127.0.0.1:8000/jobs
```

## Configuration

All settings live in `app/config.py` and can be overridden with `IMGOPT_*`
environment variables or a `.env` file:

| Variable | Default | |
|---|---|---|
| `IMGOPT_DATA_DIR` | `./data` | uploads, job folders, HF cache |
| `IMGOPT_DEVICE` | `auto` | `auto`, `cuda`, `cpu` |
| `IMGOPT_VRAM_BUDGET_MB` | detected − reserve | cap for the model manager |
| `IMGOPT_VRAM_RESERVE_MB` | `768` | headroom kept free |
| `IMGOPT_OFFLINE` | `true` | sets `HF_HUB_OFFLINE` so nothing downloads at runtime |
| `IMGOPT_PLANNER_BACKEND` | `ollama` | `ollama`, `llamacpp`, `heuristic` |
| `IMGOPT_PLANNER_MODEL` | `qwen3-vl-8b` | id from `models.yaml` |
| `IMGOPT_OLLAMA_URL` | `http://127.0.0.1:11434` | |

Models are declared in `models.yaml` (role, backend, source, VRAM estimate,
offload mode).

## Layout

```
app/
  config.py      settings (IMGOPT_* env vars)
  hardware.py    GPU / VRAM detection (torch or nvidia-smi)
  schemas.py     EditPlan + job / progress models
  pipeline.py    the six stages
  planner.py     VLM planner (Ollama / llama.cpp)
  jobs.py        single-GPU asyncio job queue + pub/sub
  main.py        FastAPI app
  models/
    registry.py  models.yaml → ModelSpec
    loaders.py   backend loaders (lazy imports)
    manager.py   VRAM budget + LRU eviction + pinning
models.yaml
tests/
```
