"""Batuta's HTTP surface, with a fake engine process and a fake ACE-Step.

server.py reads its settings at import, so each test imports it afresh with
the environment it needs.
"""

from __future__ import annotations

import base64
import importlib
import json
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

FAKE_WORKER = Path(__file__).with_name("fake_worker.py")
LYRICS = "[Verse]\nla la la"


@pytest.fixture
def make_app(monkeypatch, tmp_path):
    clients = []

    def build(**env):
        base = {
            "OUTPUT_DIR": str(tmp_path / "out"),
            "WORKER_SCRIPT": str(FAKE_WORKER),
            "YUE2_PYTHON": sys.executable,
            "HEARTMULA_PYTHON": sys.executable,
            "STABLE_AUDIO_PYTHON": sys.executable,
            "ACESTEP_URL": "http://ace.test",
        }
        base.update(env)
        for k, v in base.items():
            if v is None:
                monkeypatch.delenv(k, raising=False)
            else:
                monkeypatch.setenv(k, v)
        sys.modules.pop("server", None)
        server = importlib.import_module("server")

        async def no_gpus():  # no driver: the engine is pinned to the primary
            return {}
        monkeypatch.setattr(server, "gpu_states", no_gpus)
        client = TestClient(server.app)
        client.__enter__()
        clients.append(client)

        def ace(request: httpx.Request) -> httpx.Response:
            server.ace_seen.append(request)
            if request.url.path == "/release_task":
                return httpx.Response(200, json={"data": {"task_id": "ace-1"}, "code": 200})
            if request.url.path == "/query_result":
                return httpx.Response(200, json={"data": [
                    {"task_id": "ace-1", "status": 1, "result": "[]"}], "code": 200})
            return httpx.Response(200, json={"data": {"path": request.url.path}, "code": 200})
        server.ace_seen = []
        server.http = httpx.AsyncClient(base_url="http://ace.test", transport=httpx.MockTransport(ace))
        return server, client

    yield build
    for c in clients:
        c.__exit__(None, None, None)


def _wait(client, task_id, auth=None, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        item = client.post("/query_result", json={"task_id_list": [task_id]}, headers=auth or {}).json()["data"][0]
        if item["status"] != 0:
            return item
        time.sleep(0.1)
    raise AssertionError("task never finished")


def test_local_engine_end_to_end(make_app):
    server, client = make_app()
    r = client.post("/release_task", json={"model": "yue2", "prompt": "pop", "lyrics": LYRICS,
                                           "audio_format": "wav", "seed": 3, "use_random_seed": False})
    assert r.status_code == 200
    tid = r.json()["data"]["task_id"]
    assert tid.startswith("gw-")
    item = _wait(client, tid)
    assert item["status"] == 1
    result = json.loads(item["result"])
    assert result[0]["metas"]["seed"] == 3
    audio = client.get(result[0]["file"])
    assert audio.status_code == 200 and audio.content[:4] == b"RIFF"
    assert client.get("/health").json()["data"]["loaded_engine"] == "yue2"


def test_instrumental_engine_end_to_end(make_app):
    _, client = make_app()
    tid = client.post("/release_task", json={"model": "stable-audio-fast", "prompt": "lo-fi beat",
                                             "lyrics": "[Instrumental]", "audio_format": "wav"}).json()["data"]["task_id"]
    item = _wait(client, tid)
    assert item["status"] == 1
    assert json.loads(item["result"])[0]["metas"]["engine"] == "stable-audio-fast"
    assert client.get("/health").json()["data"]["loaded_engine"] == "stable-audio-fast"


def test_lyrics_to_an_instrumental_engine_are_a_400(make_app):
    _, client = make_app()
    r = client.post("/release_task", json={"model": "stable-audio", "prompt": "pop", "lyrics": LYRICS})
    assert r.status_code == 400 and "instrumentals only" in r.json()["error"]


def test_engine_error_fails_the_task_with_its_reason(make_app):
    _, client = make_app()
    tid = client.post("/release_task", json={"model": "yue2", "prompt": "fail", "lyrics": LYRICS}).json()["data"]["task_id"]
    item = _wait(client, tid)
    assert item["status"] == 2
    assert json.loads(item["result"])[0]["error"] == "engine said no"


def test_refusal_is_a_400_in_ace_steps_envelope(make_app):
    _, client = make_app()
    r = client.post("/release_task", json={"model": "heartmula", "prompt": "x", "lyrics": "[Instrumental]"})
    assert r.status_code == 400
    assert set(r.json()) >= {"data", "code", "error"} and "lyrics" in r.json()["error"]


def test_acestep_requests_are_forwarded_without_the_alias(make_app):
    server, client = make_app()
    r = client.post("/release_task", json={"model": "acestep", "prompt": "x"})
    assert r.json()["data"]["task_id"] == "ace-1"
    sent = json.loads(server.ace_seen[-1].content)
    assert "model" not in sent


def test_mixed_query_keeps_the_callers_order(make_app):
    _, client = make_app()
    tid = client.post("/release_task", json={"model": "yue2", "prompt": "p", "lyrics": LYRICS,
                                             "audio_format": "wav"}).json()["data"]["task_id"]
    _wait(client, tid)
    data = client.post("/query_result", json={"task_id_list": ["ace-1", tid, "gw-gone"]}).json()["data"]
    assert [d["task_id"] for d in data] == ["ace-1", tid, "gw-gone"]
    assert data[2]["status"] == 2


def test_unknown_routes_pass_through_to_acestep(make_app):
    _, client = make_app()
    assert client.get("/v1/lora/list").json()["data"]["path"] == "/v1/lora/list"


def test_models_lists_engines_with_capabilities(make_app):
    _, client = make_app()
    body = client.get("/v1/models").json()
    ids = [m["id"] for m in body["data"] if "capabilities" in m]
    assert ids[0] == "acestep"
    assert {"yue2", "heartmula", "stable-audio", "stable-audio-fast"} <= set(ids)
    assert body["default"] == "acestep"


def test_without_acestep_url_only_local_engines(make_app):
    _, client = make_app(ACESTEP_URL=None)
    body = client.get("/v1/models").json()
    assert "acestep" not in [m["id"] for m in body["data"]]
    assert body["default"] == "yue2"
    assert client.get("/v1/lora/list").status_code == 404


def test_acestep_engine_without_url_refuses_to_start(make_app):
    with pytest.raises(SystemExit, match="ACESTEP_URL"):
        make_app(ACESTEP_URL=None, ENGINES="acestep,yue2")


# --------------------------------------------------------------------------
# API key
# --------------------------------------------------------------------------


def test_key_required_except_for_health(make_app):
    _, client = make_app(API_KEY="s3cret")
    assert client.get("/health").status_code == 200
    r = client.get("/v1/models")
    assert r.status_code == 401 and r.json()["error"] == "API key required"
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_key_as_bearer_or_basic_password(make_app):
    _, client = make_app(API_KEY="s3cret")
    assert client.get("/v1/models", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    basic = base64.b64encode(b"anyone:s3cret").decode()
    assert client.get("/v1/models", headers={"Authorization": f"Basic {basic}"}).status_code == 200


def test_batutas_key_is_not_forwarded_to_acestep(make_app):
    server, client = make_app(API_KEY="s3cret")
    client.post("/release_task", json={"prompt": "x"}, headers={"Authorization": "Bearer s3cret"})
    assert "authorization" not in server.ace_seen[-1].headers


def test_without_a_key_authorization_reaches_acestep(make_app):
    server, client = make_app()
    client.post("/release_task", json={"prompt": "x"}, headers={"Authorization": "Bearer ace-token"})
    assert server.ace_seen[-1].headers["authorization"] == "Bearer ace-token"
