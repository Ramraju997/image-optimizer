import asyncio
import io
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.models import ModelManager, ModelRegistry, ModelSpec
from app.models.loaders import ModelLoadError
from app.schemas import EditPlan


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("IMGOPT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("IMGOPT_PLANNER_BACKEND", "heuristic")
    from app.config import get_settings

    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def _png(color=(90, 90, 90), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _wait(client, job_id, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.05)
    raise TimeoutError(job_id)


def test_health_and_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and "hardware" in h
    ids = {m["id"] for m in client.get("/models").json()}
    assert {"qwen3-vl-8b", "flux-kontext-dev", "stub"} <= ids


def test_job_end_to_end_with_ws(client):
    r = client.post("/jobs", data={"prompt": "make it brighter and warmer"},
                    files={"image": ("x.png", _png(), "image/png")})
    assert r.status_code == 202, r.text
    job_id = r.json()["id"]
    with client.websocket_connect(f"/jobs/{job_id}/ws") as ws:
        events = []
        while True:
            try:
                events.append(ws.receive_json())
            except Exception:
                break
            if events[-1]["status"] in ("succeeded", "failed"):
                break
    assert events[-1]["status"] == "succeeded", events[-1]
    stages = {e["stage"] for e in events if e.get("stage")}
    assert stages == {"ingest", "plan", "ground", "edit", "verify", "finalize"}
    j = _wait(client, job_id)
    assert j["plan"]["operations"][0]["op"] == "global_adjust"
    out = client.get(f"/jobs/{job_id}/output")
    assert out.status_code == 200
    img = Image.open(io.BytesIO(out.content)).convert("RGB")
    r_, g_, b_ = img.getpixel((10, 10))
    assert r_ > 90 and r_ > b_  # brighter and warmer


def test_bad_image_fails_in_ingest(client):
    r = client.post("/jobs", data={"prompt": "brighter"},
                    files={"image": ("x.png", b"not an image", "image/png")})
    j = _wait(client, r.json()["id"])
    assert j["status"] == "failed" and "[ingest]" in j["error"]


def test_editplan_validation():
    with pytest.raises(Exception):
        EditPlan.model_validate({"summary": "x", "operations": [
            {"op": "global_adjust", "target": {"kind": "whole_image"}, "instruction": "x"}]})
    with pytest.raises(Exception):
        EditPlan.model_validate({"summary": "x", "operations": [
            {"op": "local_edit", "target": {"kind": "face_part"}, "instruction": "x"}]})
    schema = EditPlan.model_json_schema()
    assert "operations" in schema["properties"]


def test_manager_lru_eviction():
    specs = [ModelSpec(id=n, role="test", backend="stub", source="none", vram_mb=mb)
             for n, mb in [("a", 400), ("b", 400), ("c", 400), ("huge", 5000)]]
    mgr = ModelManager(ModelRegistry(specs), device="cuda", budget_mb=1000)

    async def go():
        await mgr.get("a")
        await mgr.get("b")
        await mgr.get("a")          # a is now most recent
        await mgr.get("c")          # evicts b (LRU)
        assert [r["id"] for r in mgr.status()["resident"]] == ["a", "c"]
        async with mgr.use("a"):    # pinned a survives
            await mgr.get("b")      # must evict c, not a
            assert mgr.is_loaded("a") and not mgr.is_loaded("c")
        with pytest.raises(ModelLoadError):
            await mgr.get("huge")

    asyncio.run(go())


def test_diffusion_op_runs_through_editor(tmp_path, monkeypatch):
    monkeypatch.setenv("IMGOPT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("IMGOPT_PLANNER_BACKEND", "heuristic")
    monkeypatch.setenv("IMGOPT_EDITOR_MODEL", "stub")
    monkeypatch.setenv("IMGOPT_EDIT_STEPS", "4")
    from app.config import get_settings

    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        r = c.post("/jobs", data={"prompt": "change my t-shirt to a shirt"},
                   files={"image": ("x.png", _png((200, 200, 200)), "image/png")})
        j = _wait(c, r.json()["id"])
        assert j["status"] == "succeeded", j.get("error")
        assert j["plan"]["operations"][0]["op"] == "local_edit"
        assert j["report"]["edit"]["editor"] == "stub"
        assert "Keep the camera angle" in j["report"]["edit"]["prompts"][0]["prompt"]
        img = Image.open(io.BytesIO(c.get(j["output_url"]).content)).convert("RGB")
        assert img.getpixel((5, 5))[0] < 200  # stub editor darkened it
    get_settings.cache_clear()


def test_missing_editor_weights_fail_clearly(client):
    # Default editor is flux-kontext-q4; diffusers isn't installed in CI.
    r = client.post("/jobs", data={"prompt": "remove the people behind me"},
                    files={"image": ("x.png", _png(), "image/png")})
    j = _wait(client, r.json()["id"])
    assert j["status"] == "failed" and "[edit]" in j["error"]
    assert "README" in j["error"] or "download_models" in j["error"]
