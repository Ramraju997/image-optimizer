"""VLM planner: image + request -> validated EditPlan.

Backends
  * ollama    POST /api/chat with `format=<JSON schema>` (grammar-constrained)
  * llamacpp  llama-server's OpenAI endpoint with `response_format=json_schema`

Constrained decoding guarantees the *shape*; pydantic then enforces the rules
the grammar can't express (cross-field validators). If validation fails, the
errors are sent back to the model and it gets another attempt.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import logging
import re
import time
from typing import Any

import httpx
from PIL import Image
from pydantic import ValidationError

from .models.manager import ModelManager
from .pipeline import HeuristicPlanner
from .schemas import EditPlan, OpType, TargetKind

log = logging.getLogger(__name__)


class PlannerError(RuntimeError):
    pass


class PlannerUnavailable(PlannerError):
    """Backend not reachable / model missing — eligible for heuristic fallback."""


SYSTEM_PROMPT = """You are the planning module of an offline photo editor.
Look at the image and the user's request, then output ONE JSON object that matches
the provided schema. Output JSON only — no prose, no markdown.

How to choose operations:
- global_adjust: brightness/exposure, contrast, saturation, warmth (temperature),
  sharpness, black-and-white. Target whole_image. Put values in `adjustments`,
  each between -1 and 1 (0 = unchanged; ~0.2 subtle, ~0.5 strong; saturation -1 = grayscale).
- remove_object: erase something; target kind object with a short `label`.
- replace_background: target kind background; describe the new background in `instruction`.
- face_retouch: skin smoothing, blemishes, teeth whitening, eyes; target face or face_part.
- local_edit: change something specific (color of a shirt, add a hat); target the thing.
- add_object: add something new; target where it goes (object/background/whole_image).
- restyle / relight: whole-image look or lighting changes.

Rules:
- Use as few operations as possible, in the order they should run. Max 6.
- `instruction` is an imperative English prompt for an image-editing model,
  e.g. "Replace the background with a sunny beach, keep the person unchanged".
- `label` is a short noun phrase that a segmentation model can find, e.g. "red car",
  "man on the left". Use `instance` (0 = leftmost) when there are several.
- Set preserve_identity true whenever a real person's face appears in the edited area.
- `summary`: one sentence restating the request. `image_description`: one or two
  sentences about what the image shows.
- If the request is impossible or harmful (sexualising real people, removing
  watermarks from others' work, forging documents, impersonation), set refused=true,
  give refusal_reason, and still include one placeholder operation.
"""


# --------------------------------------------------------------------------- #
# Schema helpers
# --------------------------------------------------------------------------- #
def _inline_refs(schema: dict) -> dict:
    """Resolve $ref/$defs and drop titles: smaller, and every grammar compiler handles it."""
    defs = schema.get("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].split("/")[-1]
                merged = {**walk(copy.deepcopy(defs[name])),
                          **{k: walk(v) for k, v in node.items() if k != "$ref"}}
                return merged
            return {k: walk(v) for k, v in node.items() if k not in ("$defs", "title")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


EDIT_PLAN_SCHEMA = _inline_refs(EditPlan.model_json_schema())


def _encode_image(img: Image.Image, max_side: int) -> str:
    im = img.convert("RGB")
    if max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> dict:
    text = _FENCE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def _format_errors(e: ValidationError | json.JSONDecodeError) -> str:
    if isinstance(e, json.JSONDecodeError):
        return f"Your reply was not valid JSON ({e.msg} at position {e.pos})."
    lines = []
    for err in e.errors()[:12]:
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        lines.append(f"- {loc}: {err['msg']}")
    return "Your JSON did not pass validation:\n" + "\n".join(lines)


def normalize(plan: EditPlan) -> EditPlan:
    """Safety-net defaults the model sometimes forgets."""
    for op in plan.operations:
        if op.op != OpType.global_adjust and op.target.kind in (
                TargetKind.face, TargetKind.face_part, TargetKind.person):
            op.preserve_identity = True
    return plan


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class VLMPlanner:
    def __init__(self, *, backend: str, base_url: str, model: str,
                 manager: ModelManager | None = None, model_id: str | None = None,
                 timeout_s: float = 180.0, max_attempts: int = 3, image_max_side: int = 1024,
                 fallback: HeuristicPlanner | None = None,
                 transport: httpx.AsyncBaseTransport | None = None):
        if backend not in ("ollama", "llamacpp"):
            raise ValueError(f"unknown planner backend {backend}")
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.manager = manager
        self.model_id = model_id
        self.timeout_s = timeout_s
        self.max_attempts = max(1, max_attempts)
        self.image_max_side = image_max_side
        self.fallback = fallback
        self._transport = transport

    def _client(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.base_url, transport=self._transport,
                                 timeout=httpx.Timeout(timeout or self.timeout_s, connect=5.0))

    # ---- health -----------------------------------------------------------
    async def health(self) -> dict:
        info: dict[str, Any] = {"backend": self.backend, "url": self.base_url, "model": self.model,
                                "fallback": self.fallback is not None}
        try:
            async with self._client(5.0) as c:
                if self.backend == "ollama":
                    r = await c.get("/api/tags")
                    r.raise_for_status()
                    names = {m.get("name") for m in r.json().get("models", [])}
                    want = self.model if ":" in self.model else f"{self.model}:latest"
                    info["reachable"] = True
                    info["model_available"] = want in names
                else:
                    r = await c.get("/health")
                    info["reachable"] = r.status_code == 200
                    info["model_available"] = info["reachable"]
        except httpx.HTTPError as e:
            info["reachable"] = False
            info["error"] = str(e) or type(e).__name__
        return info

    # ---- planning ---------------------------------------------------------
    async def plan(self, image: Image.Image, prompt: str) -> tuple[EditPlan, dict]:
        try:
            if self.manager and self.model_id and self.backend == "ollama":
                # Account the VLM's VRAM so the manager evicts editors first.
                async with self.manager.use(self.model_id):
                    return await self._plan(image, prompt)
            return await self._plan(image, prompt)
        except PlannerUnavailable as e:
            if self.fallback is None:
                raise PlannerError(f"planner unavailable: {e}") from e
            log.warning("VLM planner unavailable (%s); using heuristic fallback", e)
            plan, meta = await self.fallback.plan(image, prompt)
            return plan, {**meta, "fallback_reason": str(e)}

    async def _plan(self, image: Image.Image, prompt: str) -> tuple[EditPlan, dict]:
        img_b64 = _encode_image(image, self.image_max_side)
        user_text = (f"User request: {prompt}\n"
                     f"Image size: {image.width}x{image.height}.\n"
                     "Return the EditPlan JSON.")
        history: list[dict] = []  # assistant/user turns added on retries
        attempts: list[dict] = []
        t0 = time.perf_counter()
        async with self._client() as client:
            for attempt in range(1, self.max_attempts + 1):
                raw = await self._call(client, img_b64, user_text, history)
                try:
                    plan = normalize(EditPlan.model_validate(extract_json(raw)))
                except (ValidationError, json.JSONDecodeError) as e:
                    feedback = _format_errors(e)
                    log.info("planner attempt %d invalid: %s", attempt, feedback)
                    attempts.append({"attempt": attempt, "error": feedback})
                    history += [{"role": "assistant", "content": raw[:4000]},
                                {"role": "user", "content": feedback +
                                 "\nReturn the corrected JSON object only."}]
                    continue
                return plan, {"planner": f"vlm:{self.backend}", "model": self.model,
                              "attempts": attempt, "errors": attempts,
                              "latency_s": round(time.perf_counter() - t0, 2)}
        raise PlannerError(f"no valid EditPlan after {self.max_attempts} attempts: "
                           f"{attempts[-1]['error'] if attempts else 'unknown'}")

    async def _call(self, client: httpx.AsyncClient, img_b64: str, user_text: str,
                    history: list[dict]) -> str:
        try:
            if self.backend == "ollama":
                body = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_text, "images": [img_b64]},
                        *history,
                    ],
                    "format": EDIT_PLAN_SCHEMA,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {"temperature": 0, "num_ctx": 8192},
                }
                r = await client.post("/api/chat", json=body)
                if r.status_code == 404:
                    raise PlannerUnavailable(
                        f"model '{self.model}' not found in Ollama — run: ollama pull {self.model}")
                r.raise_for_status()
                return r.json()["message"]["content"]

            body = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    ]},
                    *history,
                ],
                "temperature": 0,
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "EditPlan", "strict": True,
                                                    "schema": EDIT_PLAN_SCHEMA}},
            }
            r = await client.post("/v1/chat/completions", json=body)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise PlannerUnavailable(f"cannot reach {self.backend} at {self.base_url}") from e
        except httpx.HTTPStatusError as e:
            raise PlannerError(f"{self.backend} returned HTTP {e.response.status_code}: "
                               f"{e.response.text[:300]}") from e
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise PlannerError(f"unexpected {self.backend} response shape: {e}") from e


def build_planner(settings, registry, manager):
    """Pick the planner from settings."""
    if settings.planner_backend == "heuristic":
        return HeuristicPlanner()
    fallback = HeuristicPlanner() if settings.planner_fallback_heuristic else None
    common = dict(timeout_s=settings.planner_timeout_s, max_attempts=settings.planner_max_attempts,
                  image_max_side=settings.planner_image_max_side, fallback=fallback)
    if settings.planner_backend == "ollama":
        spec = registry.get(settings.planner_model)
        if spec.backend != "ollama":
            raise ValueError(f"planner_model '{spec.id}' is not an ollama model")
        return VLMPlanner(backend="ollama", base_url=settings.ollama_url, model=spec.source,
                          manager=manager, model_id=spec.id, **common)
    return VLMPlanner(backend="llamacpp", base_url=settings.llamacpp_url,
                      model=settings.planner_model, **common)
