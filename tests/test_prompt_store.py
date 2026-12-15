import asyncio
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import Mock

import httpx
import pytest
from bson import ObjectId
from PIL import Image
from pymongo.errors import ServerSelectionTimeoutError

from app.integrations.prompt_store import (
    COLLECTIONS, bind_prompt, post_openai, prompt_session, record_call, record_prompt, run_with_prompts,
)
from scripts.seed_prompt_templates import templates


def test_production_blocks_seed_and_standalone_jobs(monkeypatch):
    from app.integrations import prompt_store
    from scripts import seed_prompt_templates

    monkeypatch.setenv("MONGODB_ENVIRONMENT", "production")
    connection = Mock(side_effect=AssertionError("Unexpected database access"))
    monkeypatch.setattr(seed_prompt_templates, "database_connection", connection)
    monkeypatch.setattr(prompt_store, "database_connection", connection)
    with pytest.raises(SystemExit, match="restricted to development"):
        asyncio.run(seed_prompt_templates.main())
    assert prompt_store.run_script_with_prompts("tryon", "benchmark", lambda: "ok") == "ok"
    connection.assert_not_called()


def test_production_does_not_fall_back_to_development(monkeypatch):
    from app.integrations import mongodb

    monkeypatch.setenv("MONGODB_ENVIRONMENT", "production")
    monkeypatch.delenv("MONGODB_URI_PRODUCTION", raising=False)
    monkeypatch.setenv("MONGODB_URI_DEVELOPMENT", "development-only")
    client = Mock(side_effect=AssertionError("Unexpected database access"))
    monkeypatch.setattr(mongodb, "AsyncMongoClient", client)

    async def run():
        async with mongodb.database_connection() as db:
            assert db is None

    asyncio.run(run())
    client.assert_not_called()


def test_production_excludes_test_lab_and_test_client(monkeypatch):
    from app.integrations.prompt_store import capture_request_prompts

    monkeypatch.setenv("MONGODB_ENVIRONMENT", "production")
    collection = AsyncMock()

    def pipeline():
        record_call("openai", "model", "garment_inventory", "inventory")
        record_prompt("cloth", "dress", "job", "item", "generation")

    async def run():
        for name, host in [("start_test_lab_run", "127.0.0.1"), ("resume_test_lab_run", "127.0.0.1"),
                           ("generate_garment_endpoint", "testclient"), ("generate_garment_endpoint", "127.0.0.1")]:
            request = SimpleNamespace(
                scope={"endpoint": SimpleNamespace(__name__=name)}, client=SimpleNamespace(host=host),
                app=SimpleNamespace(state=SimpleNamespace(db={"cloth_prompts": collection})),
                url=SimpleNamespace(path="/api/" + name),
            )
            async for _ in capture_request_prompts(request):
                await run_with_prompts(request, pipeline)

    asyncio.run(run())
    collection.insert_one.assert_awaited_once()
    collection.update_one.assert_awaited_once()
    assert collection.insert_one.await_args.args[0]["endpoint"] == "/api/generate_garment_endpoint"


def _upload():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, "PNG")
    return ("source.png", buffer.getvalue(), "image/png")


def test_provider_calls_are_saved_even_when_upload_validation_fails(monkeypatch):
    from app.main import app

    db = {name: AsyncMock() for name in COLLECTIONS.values()}
    monkeypatch.setattr(app.state, "db", db, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret")
    monkeypatch.setenv("FLUX1_API_KEY", "test-secret")

    def reject(self, url, **kwargs):
        assert "test-secret" in kwargs["headers"]["Authorization"]
        return httpx.Response(429, request=httpx.Request("POST", url), json={"error": {}})

    monkeypatch.setattr(httpx.Client, "post", reject)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for path, field, feature in [
                ("generate-avatar/photo", "file", "avatar"), ("generate-cloth", "file", "cloth"),
                ("qwen-image", "original_image", "cloth"), ("generate-jewelry", "file", "jewellery"),
                ("virtual-tryon", "avatar", "tryon"),
            ]:
                response = await client.post("/api/" + path, files={field: _upload()})
                assert response.status_code == 503
                row = db[COLLECTIONS[feature]].insert_one.await_args.args[0]
                assert row["endpoint"] == "/api/" + path
                assert row["stage"].startswith("upload_validation")
                query, update = db[COLLECTIONS[feature]].update_one.await_args.args
                assert query == {"_id": row["_id"]}
                assert update["$set"]["status"] == "failed"
                assert update["$set"]["estimated_cost_usd"] is None
                assert row["user_content"] == [{"type": "image", "detail": "high"}]
                assert "test-secret" not in str(row) and "base64" not in str(row)

    asyncio.run(run())


def test_avatar_tracks_exact_inputs_in_order(monkeypatch, tmp_path):
    from app.main import app
    from app.core.avatar import pipeline

    collection = AsyncMock()
    monkeypatch.setattr(app.state, "db", {"avatar_prompts": collection}, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "mock-key")
    monkeypatch.setenv("FLUX1_API_KEY", "mock-key")
    monkeypatch.setattr(pipeline, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "crop_bust_up_portrait", lambda image, **kwargs: image)
    monkeypatch.setattr("app.integrations.flux1.client.time.sleep", lambda _: None)
    sent = []
    answers = iter([{"face_visible": True, "face_medium": "photographic"}, {}, {"decision": "accepted"}])

    def handle(request):
        if request.method == "POST":
            payload = json.loads(request.content)
            if "messages" in payload:
                sent.append(payload["messages"][0]["content"])
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(next(answers))}}]})
            sent.append(payload["prompt"])
            return httpx.Response(202, json={"id": "gen_test", "status": "queued"})
        if request.url.host == "flux1.ai":
            return httpx.Response(200, json={
                "status": "succeeded", "output": {"images": [{"url": "https://r2.flux1.ai/test.png"}]},
            })
        return httpx.Response(200, content=_upload()[1])

    http_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: http_client(transport=httpx.MockTransport(handle)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/generate-avatar", files={"file": _upload()})
            assert response.status_code == 200, response.text[:200]

    asyncio.run(run())
    rows = sorted((call.args[0] for call in collection.insert_one.await_args_list), key=lambda x: x["sequence"])
    assert [row["stage"] for row in rows] == [
        "upload_validation", "identity_analysis", "image_generation", "avatar_review",
    ]
    assert [row["prompt"] for row in rows] == sent
    assert rows[1]["user_content"][0]["type"] == "text"
    assert rows[-1]["provider"] == "openai" and rows[2]["provider"] == "flux1"
    writes = collection.update_one.await_args_list
    updates = {c.args[0]["_id"]: c.args[1]["$set"] for c in writes if "$set" in c.args[1]}
    assert set(updates) == {r["_id"] for r in rows if r["provider"] == "openai"}
    for metrics in updates.values():
        assert metrics["status"] == "success" and metrics["latency_ms"] >= 0
        assert metrics["input_tokens"] is None and metrics["estimated_cost_usd"] is None
    assert rows[0]["cache_status"] == "not_applicable"
    result = next(c.args[1]["$setOnInsert"] for c in writes if "$setOnInsert" in c.args[1])
    assert {row["request_id"] for row in rows} == {result["request_id"]}
    assert {row["job_id"] for row in rows[1:]} == {result["job_id"]}
    assert {row["item_id"] for row in rows} == {result["item_id"]}
    for row in [*rows, result]:
        assert all(isinstance(v, ObjectId) for k, v in row.items() if k.endswith("_id"))


@pytest.mark.parametrize("model,cost", [
    ("gpt-4o-mini-2024-07-18", 0.000525), ("gpt-4o", 0.00875), ("unknown", None),
])
def test_openai_usage_and_cache(model, cost, monkeypatch):
    from collections import OrderedDict
    from time import monotonic
    from app.core.tryon import stylist

    collection = AsyncMock()
    client = Mock()
    client.post.return_value = httpx.Response(200, json={
        "model": model, "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 500,
                  "prompt_tokens_details": {"cached_tokens": 1000}},
    })
    payload = {"model": "gpt-4o-mini", "messages": [{"content": "system"}, {"content": "user"}],
               "response_format": {"type": "json_object"}}
    result = {"_style_context": "cached"}
    monkeypatch.setattr(stylist, "_garment_cache", OrderedDict(key=(monotonic() + 60, result)))

    async def run():
        async with prompt_session({"tryon_prompts": collection}, "tryon", "/tryon"):
            assert await asyncio.to_thread(post_openai, client, "garment_analysis", "url",
                                          headers={}, json=payload) is client.post.return_value
            assert stylist._cached_garment_analysis("key", {"index": 2}, 2, "", model, "") is result
            client.post.side_effect = httpx.ReadTimeout("timeout")
            with pytest.raises(httpx.ReadTimeout):
                post_openai(client, "review", "url", headers={}, json=payload)

    asyncio.run(run())
    call, hit, failure = sorted((c.args[0] for c in collection.insert_one.await_args_list),
                                key=lambda row: row["sequence"])
    updates = {c.args[0]["_id"]: c.args[1]["$set"] for c in collection.update_one.await_args_list}
    assert call["status"] == "pending" and call["cache_status"] == "miss"
    metrics = updates[call["_id"]]
    assert metrics["status"] == "success" and metrics["response_model"] == model
    assert metrics["input_tokens"] == 2000 and metrics["output_tokens"] == 500
    assert metrics["total_tokens"] == 2500 and metrics["cached_tokens"] == 1000
    assert metrics["estimated_cost_usd"] == cost
    assert hit["kind"] == "cache" and hit["cache_status"] == "hit"
    assert hit["total_tokens"] == hit["estimated_cost_usd"] == 0
    assert hit["_id"] not in updates
    assert updates[failure["_id"]]["status"] == "failed"
    assert updates[failure["_id"]]["latency_ms"] >= 0


def test_templates_have_stable_unique_category_keys():
    rows = list(templates())
    assert {feature for feature, *_ in rows} == set(COLLECTIONS)
    assert len({row[:3] for row in rows}) == len(rows)
    assert all(category and name and prompt.strip() for _, category, name, prompt in rows)


def test_parallel_calls_keep_request_and_item_ids_separate():
    db = {"tryon_prompts": AsyncMock()}

    def analyze(job, index):
        bind_prompt(item_id=f"garment_{index}")
        record_call("openai", "test-model", "garment_analysis", f"{job}-{index}")

    async def request(job):
        async with prompt_session(db, "tryon", "/api/virtual-tryon"):
            bind_prompt(job_id=job)
            await asyncio.gather(*(asyncio.to_thread(analyze, job, i) for i in range(3)))
            record_call("openai", "test-model", "pose_planning", "pose")

    async def run():
        await asyncio.gather(request("first"), request("second"))

    asyncio.run(run())
    rows = [call.args[0] for call in db["tryon_prompts"].insert_one.await_args_list]
    assert len({row["request_id"] for row in rows}) == 2
    for job in ("first", "second"):
        group = [row for row in rows if row["job_key"] == job]
        assert len({row["job_id"] for row in group}) == 1
        assert len({row["request_id"] for row in group}) == 1
        assert sorted(row["sequence"] for row in group) == [1, 2, 3, 4]
        assert {row["item_key"] for row in group if "item_id" in row} == {"garment_0", "garment_1", "garment_2"}
        assert "item_id" not in next(row for row in group if row["stage"] == "pose_planning")


def test_failed_call_insert_does_not_block_later_stages():
    collection = AsyncMock()
    collection.insert_one.side_effect = [ServerSelectionTimeoutError("offline"), None]

    async def run():
        async with prompt_session({"cloth_prompts": collection}, "cloth", "/api/generate-cloth"):
            record_call("openai", "test-model", "garment_inventory", "inventory")
            record_call("openai", "test-model", "garment_inventory_audit", "audit")

    asyncio.run(run())
    assert collection.insert_one.await_count == 2


def test_parallel_prompt_writes_are_scoped_and_idempotent():
    db = {name: AsyncMock() for name in COLLECTIONS.values()}
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=db)))

    def pipeline(feature):
        with ThreadPoolExecutor(2) as pool:
            jobs = [
                pool.submit(copy_context().run, record_prompt, feature, " Dress ", "job", item,
                            "Use <image1>", provider={"submitted_prompt": "Use reference image 1"})
                for item in ("a", "b")
            ]
            for job in jobs:
                job.result()
        record_prompt(feature, "empty", "job", "c", "")
        return {"success": True}

    async def run():
        return await asyncio.gather(*(run_with_prompts(request, pipeline, feature) for feature in COLLECTIONS))

    assert asyncio.run(run()) == [{"success": True}] * 4
    for collection in db.values():
        writes = collection.update_one.await_args_list
        assert len(writes) == 2
        assert {call.args[0]["item_key"] for call in writes} == {"a", "b"}
        assert len({call.args[1]["$setOnInsert"]["job_id"] for call in writes}) == 1
        for call in writes:
            assert call.kwargs["upsert"]
            row = call.args[1]["$setOnInsert"]
            assert all(isinstance(row[k], ObjectId) for k in ("_id", "job_id", "item_id"))
            assert call.args[0] == {"kind": "generated", "job_key": "job", "item_key": row["item_key"]}
            assert row["category"] == "dress"
            assert row["prompt"] == "Use <image1>"
            assert row["submitted_prompt"] == "Use reference image 1"


def test_missing_database_or_write_failure_keeps_generation_result():
    collection = AsyncMock()
    collection.update_one.side_effect = ServerSelectionTimeoutError("offline")

    def pipeline():
        record_prompt("avatar", "realistic", "job", "avatar", "portrait")
        return "success"

    for db in (None, {"avatar_prompts": collection}):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=db)))
        assert asyncio.run(run_with_prompts(request, pipeline)) == "success"
    collection.update_one.assert_awaited_once()


def test_native_refs_survive_and_batch_item_keys_are_scoped():
    collection = AsyncMock()
    original = ObjectId()

    async def run():
        async with prompt_session({"jewellery_prompts": collection}, "jewellery", "/api/generate-jewelry"):
            bind_prompt(run_id=original, case_id=str(original), comparison_id="model-a")
            for job in ["first", "first", "second"]:
                bind_prompt(job_id=job, item_id="jewelry_001")
                record_call("openai", "model-a", "jewellery_fidelity", "check")

    asyncio.run(run())
    rows = sorted((c.args[0] for c in collection.insert_one.await_args_list), key=lambda r: r["sequence"])
    assert rows[0]["item_id"] == rows[1]["item_id"] != rows[2]["item_id"]
    assert rows[0]["job_id"] == rows[1]["job_id"] != rows[2]["job_id"]
    assert len({row["_id"] for row in rows}) == 3
    for row in rows:
        assert row["case_id"] == row["run_id"] == original
        assert all(isinstance(v, ObjectId) for k, v in row.items() if k.endswith("_id"))
