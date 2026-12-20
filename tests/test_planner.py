import asyncio
import json

import httpx
import pytest
from PIL import Image

from app.pipeline import HeuristicPlanner
from app.planner import EDIT_PLAN_SCHEMA, PlannerError, VLMPlanner, extract_json

IMG = Image.new("RGB", (2000, 1000), (120, 100, 80))

GOOD = {
    "summary": "Remove the bin and warm the photo",
    "image_description": "A street with a green bin on the left.",
    "operations": [
        {"op": "remove_object", "target": {"kind": "object", "label": "green bin", "instance": 0},
         "instruction": "Remove the green bin and fill in the pavement naturally", "strength": 0.8},
        {"op": "global_adjust", "target": {"kind": "whole_image"}, "instruction": "Warm it up",
         "strength": 1.0, "adjustments": {"temperature": 0.3}},
        {"op": "face_retouch", "target": {"kind": "face_part", "face_part": "skin"},
         "instruction": "Smooth skin lightly"},
    ],
}
# Shape-valid but breaks a cross-field rule (object target without label).
BAD = {**GOOD, "operations": [{"op": "remove_object", "target": {"kind": "object"},
                               "instruction": "Remove it"}]}


def ollama_mock(replies, seen):
    replies = list(replies)

    def handler(req: httpx.Request):
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:8b"}]})
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(200, json={"message": {"role": "assistant",
                                                     "content": replies.pop(0)}})

    return httpx.MockTransport(handler)


def run(coro):
    return asyncio.run(coro)


def test_schema_is_self_contained():
    s = json.dumps(EDIT_PLAN_SCHEMA)
    assert "$ref" not in s and "$defs" not in s
    assert EDIT_PLAN_SCHEMA["properties"]["operations"]["items"]["properties"]["op"]["enum"]


def test_ollama_valid_first_try():
    seen = []
    p = VLMPlanner(backend="ollama", base_url="http://x", model="qwen3-vl:8b",
                   transport=ollama_mock([json.dumps(GOOD)], seen))
    plan, meta = run(p.plan(IMG, "remove the bin, make it warmer"))
    assert meta["attempts"] == 1 and meta["planner"] == "vlm:ollama"
    assert [o.op.value for o in plan.operations] == ["remove_object", "global_adjust", "face_retouch"]
    assert plan.operations[2].preserve_identity is True  # normalize() safety net
    req = seen[0]
    assert req["format"] == EDIT_PLAN_SCHEMA and req["stream"] is False
    assert req["options"]["temperature"] == 0
    assert len(req["messages"][1]["images"]) == 1
    from base64 import b64decode
    from io import BytesIO
    sent = Image.open(BytesIO(b64decode(req["messages"][1]["images"][0])))
    assert max(sent.size) == 1024  # downscaled before sending


def test_ollama_retries_with_validation_feedback():
    seen = []
    p = VLMPlanner(backend="ollama", base_url="http://x", model="qwen3-vl:8b",
                   transport=ollama_mock(["```json\n" + json.dumps(BAD) + "\n```",
                                          json.dumps(GOOD)], seen))
    plan, meta = run(p.plan(IMG, "remove the bin"))
    assert meta["attempts"] == 2 and "label is required" in meta["errors"][0]["error"]
    retry_msgs = seen[1]["messages"]
    assert retry_msgs[-2]["role"] == "assistant"
    assert "did not pass validation" in retry_msgs[-1]["content"]


def test_gives_up_after_max_attempts():
    p = VLMPlanner(backend="ollama", base_url="http://x", model="qwen3-vl:8b", max_attempts=2,
                   transport=ollama_mock(["not json", json.dumps(BAD)], []))
    with pytest.raises(PlannerError, match="after 2 attempts"):
        run(p.plan(IMG, "x"))


def test_unreachable_falls_back_to_heuristic():
    def boom(req):
        raise httpx.ConnectError("refused", request=req)

    p = VLMPlanner(backend="ollama", base_url="http://x", model="qwen3-vl:8b",
                   fallback=HeuristicPlanner(), transport=httpx.MockTransport(boom))
    plan, meta = run(p.plan(IMG, "make it brighter"))
    assert meta["planner"] == "heuristic" and "cannot reach" in meta["fallback_reason"]
    assert plan.operations[0].op.value == "global_adjust"
    h = run(p.health())
    assert h["reachable"] is False


def test_unreachable_without_fallback_errors():
    def boom(req):
        raise httpx.ConnectError("refused", request=req)

    p = VLMPlanner(backend="ollama", base_url="http://x", model="m",
                   transport=httpx.MockTransport(boom))
    with pytest.raises(PlannerError, match="unavailable"):
        run(p.plan(IMG, "x"))


def test_llamacpp_request_shape():
    seen = []

    def handler(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(GOOD)}}]})

    p = VLMPlanner(backend="llamacpp", base_url="http://x", model="qwen3-vl",
                   transport=httpx.MockTransport(handler))
    plan, meta = run(p.plan(IMG, "x"))
    assert meta["planner"] == "vlm:llamacpp"
    rf = seen[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == EDIT_PLAN_SCHEMA
    content = seen[0]["messages"][1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert run(p.health())["reachable"] is True


def test_health_reports_missing_model():
    p = VLMPlanner(backend="ollama", base_url="http://x", model="qwen3-vl:4b",
                   transport=ollama_mock([], []))
    h = run(p.health())
    assert h["reachable"] is True and h["model_available"] is False


def test_extract_json_tolerates_chatter():
    assert extract_json('Sure! {"a": 1} hope that helps')["a"] == 1
