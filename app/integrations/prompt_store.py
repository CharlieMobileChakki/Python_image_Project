"""Store provider inputs and generated results in the four feature collections."""
import asyncio
from concurrent.futures import Future
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from itertools import count
import logging
from time import perf_counter

from bson import ObjectId
from fastapi import Request
from pymongo import ASCENDING, DESCENDING, timeout
from pymongo.errors import PyMongoError
from starlette.concurrency import run_in_threadpool

from app.integrations.mongodb import database_connection, mongodb_environment
from app.integrations.openai_usage import response_metrics

logger = logging.getLogger(__name__)

COLLECTIONS = {
    "avatar": "avatar_prompts",
    "cloth": "cloth_prompts",
    "jewellery": "jewellery_prompts",
    "tryon": "tryon_prompts",
}

# Starlette copies this request-local context into its synchronous worker.
_pending: ContextVar[list | None] = ContextVar("pending_prompts", default=None)
_session = ContextVar("prompt_session", default=None)
_fields = ContextVar("prompt_fields", default=None)
_references = ContextVar("prompt_references", default=None)

_FEATURES = {
    "generate_avatar_endpoint": "avatar",
    "generate_garment_endpoint": "cloth",
    "qwen_image_endpoint": "cloth",
    "jewelry_studio_endpoint": "jewellery",
    "virtual_tryon": "tryon",
    "analyze_pose": "tryon",
}


async def prepare_prompt_collections(db):
    if db is None:
        return
    for name in COLLECTIONS.values():
        try:
            await db[name].create_index([("category", ASCENDING), ("created_at", DESCENDING)])
            await db[name].create_index([("request_id", ASCENDING), ("sequence", ASCENDING)], sparse=True)
            await db[name].create_index([("request_id", ASCENDING), ("source_image_key", ASCENDING)], sparse=True)
            if name == COLLECTIONS["tryon"]:
                await db[name].create_index([("tryon_look_key", ASCENDING), ("created_at", ASCENDING)], sparse=True)
            await db[name].create_index("template_key", unique=True, sparse=True)
            await db[name].create_index(
                [("job_key", ASCENDING), ("item_key", ASCENDING)],
                unique=True, partialFilterExpression={"kind": "generated"},
            )
        except PyMongoError as exc:
            logger.warning("Prompt index unavailable for %s (%s)", name, type(exc).__name__)


@asynccontextmanager
async def prompt_session(db, feature, endpoint):
    """Start before validation. Worker threads submit writes to the database's own loop."""
    if db is None or feature is None:
        yield
        return
    writes = []
    session = _session.set((asyncio.get_running_loop(), db[COLLECTIONS[feature]], writes, count(1)))
    references = _references.set({})
    fields = _fields.set({
        "request_id": ObjectId(), "feature": feature, "endpoint": endpoint, "category": "all",
        "source_image_count": 1,
    })
    try:
        yield
    finally:
        _fields.reset(fields)
        _references.reset(references)
        _session.reset(session)
        if writes:
            await asyncio.gather(*(asyncio.wrap_future(f) for f in writes))


async def capture_request_prompts(request: Request):
    endpoint = request.scope["endpoint"].__name__
    feature = _FEATURES.get(endpoint)
    if mongodb_environment() == "production":
        if request.client and request.client.host == "testclient":
            feature = None
    elif endpoint in {"start_test_lab_run", "resume_test_lab_run"}:
        feature = "cloth"
    async with prompt_session(getattr(request.app.state, "db", None), feature, request.url.path):
        yield


def run_script_with_prompts(feature, endpoint, func, *args, **kwargs):
    """Give standalone jobs the same prompt capture as a FastAPI request."""
    if mongodb_environment() != "development":
        return func(*args, **kwargs)

    async def run():
        async with database_connection() as db:
            async with prompt_session(db, feature, endpoint):
                return await asyncio.to_thread(func, *args, **kwargs)

    return asyncio.run(run())


def bind_prompt(**fields):
    """Copy on update so parallel work cannot overwrite another item's identifiers."""
    if _session.get() is not None:
        if "category" in fields:
            fields["category"] = str(fields["category"] or "").strip().lower() or "all"
        _fields.set({**_fields.get(), **fields})


def _mongo_document(**fields):
    """Keep API labels in *_key and share BSON references across parallel stages."""
    row = {**(_fields.get() or {}), **fields, "_id": ObjectId()}
    references = _references.get()
    if references is None:
        references = {}
    job = row.get("job_id")
    for field, value in list(row.items()):
        if field == "_id" or not field.endswith("_id"):
            continue
        if value is None:
            del row[field]
            continue
        if field != "request_id":
            row[field[:-3] + "_key"] = str(value)
        if ObjectId.is_valid(value):
            row[field] = ObjectId(value)
            continue
        # A batch may reuse jewelry_001 in several distinct product jobs.
        scope = job if field in ("item_id", "comparison_id") else None
        key = (field, scope, value)
        # Upload validation can identify the item before a job exists.
        earlier = references.get((field, None, value))
        row[field] = references.setdefault(key, earlier or ObjectId())
    return row


async def _insert_call(collection, row, completion):
    try:
        with timeout(3):
            await collection.insert_one(row)
        if completion is not None:
            # Wait outside the database timeout. A response can arrive before the insert.
            metrics = await asyncio.wrap_future(completion)
            with timeout(3):
                await collection.update_one({"_id": row["_id"]}, {"$set": metrics})
    except PyMongoError as exc:
        logger.warning("Prompt save failed for %s (%s)", row["stage"], type(exc).__name__)


def record_call(provider, model, stage, prompt, *, kind="call", completion=None, **details):
    session = _session.get()
    if session is None:
        return
    loop, collection, writes, sequence = session
    row = _mongo_document(
        kind=kind, provider=provider, model=model, stage=stage, sequence=next(sequence),
        prompt=prompt, created_at=datetime.now(timezone.utc), **details,
    )
    if not loop.is_closed():
        writes.append(asyncio.run_coroutine_threadsafe(_insert_call(collection, row, completion), loop))


def record_garment_cache_hit(garment, model, source, latency_ms):
    if _session.get() is None:
        return
    record_call(
        "application", model, "garment_analysis", None, kind="cache",
        item_id=f"garment_{garment['index']}", category=garment.get("role_hint") or "garment",
        cache_status="hit", cache_source=source, latency_ms=round(latency_ms, 3),
        status="success", input_tokens=0, output_tokens=0, total_tokens=0,
        cached_tokens=0, estimated_cost_usd=0.0,
    )


def post_openai(client, stage, url, *, headers, json, **details):
    """Capture the exact text and ordered reference slots, never the request headers or image URLs."""
    if _session.get() is None:
        return client.post(url, headers=headers, json=json)
    system, user = json["messages"]
    content = user["content"]
    if isinstance(content, list):
        content = [
            {"type": "text", "text": part["text"]} if part["type"] == "text"
            else {"type": "image", "detail": part.get("image_url", {}).get("detail", "auto")}
            for part in content
        ]
    user_prompt_characters = (
        sum(len(part.get("text", "")) for part in content if part.get("type") == "text")
        if isinstance(content, list)
        else len(content) if isinstance(content, str) else 0
    )
    system_prompt_characters = len(system.get("content", "")) if isinstance(system.get("content"), str) else 0
    image_input_count = sum(1 for part in content if part.get("type") == "image") if isinstance(content, list) else 0
    completion = Future()
    completion.set_running_or_notify_cancel()
    record_call(
        "openai", json["model"], stage, system["content"], user_content=content,
        system_prompt_characters=system_prompt_characters,
        user_prompt_characters=user_prompt_characters,
        prompt_characters=system_prompt_characters + user_prompt_characters,
        image_input_count=image_input_count,
        response_format=json.get("response_format"), temperature=json.get("temperature"),
        max_tokens=json.get("max_tokens"), completion=completion, status="pending",
        cache_status="miss" if stage == "garment_analysis" else "not_applicable", **details,
    )
    response = None
    started = perf_counter()
    try:
        response = client.post(url, headers=headers, json=json)
        return response
    finally:
        elapsed = round((perf_counter() - started) * 1000, 3)
        try:
            metrics = response_metrics(response, json["model"])
        except Exception as exc:
            logger.warning("OpenAI usage unavailable (%s)", type(exc).__name__)
            metrics = response_metrics(None, json["model"])
        completion.set_result({**metrics, "latency_ms": elapsed})


def record_prompt(feature, category, job_id, item_id, prompt, *, provider=None, **details):
    pending = _pending.get()
    if pending is None or not isinstance(prompt, str) or not prompt.strip():
        return
    provider = provider or {}
    job_id = job_id or provider.get("job_id") or ObjectId()
    document = _mongo_document(
        kind="generated", stage="generation_result", job_id=job_id, item_id=item_id,
        category=str(category or "").strip().lower() or "unknown",
        prompt=prompt,
        prompt_characters=len(provider.get("submitted_prompt") or prompt),
        prompt_tokens=None,
        image_count=1, output_image_count=1,
        created_at=datetime.now(timezone.utc), **details,
    )
    if provider.get("submitted_prompt") and provider["submitted_prompt"] != prompt:
        document["submitted_prompt"] = provider["submitted_prompt"]
    if provider:
        document.update({
            "generation_provider": "flux1",
            "generation_model": provider.get("model"),
            "generation_model_id": provider.get("model_id"),
            "provider_job_id": provider.get("job_id"),
            "reference_image_count": provider.get("reference_image_count"),
            "output_image_count": provider.get("output_image_count", 1),
            "requested_width": provider.get("requested_width"),
            "requested_height": provider.get("requested_height"),
            "native_width": provider.get("native_width"),
            "native_height": provider.get("native_height"),
            "generation_parameters": provider.get("parameters"),
            "credits": provider.get("credits"),
            "charged_credits": provider.get("charged_credits"),
            "estimated_credits": provider.get("estimated_credits"),
            "credits_refunded": provider.get("credits_refunded"),
            "cost_unit": provider.get("cost_unit", "flux_credits"),
            "estimated_cost_usd": provider.get("estimated_cost_usd"),
            "cost_source": provider.get("cost_source", "unavailable"),
            "generation_timings_ms": provider.get("timings_ms"),
        })
    pending.append((COLLECTIONS[feature], document))


async def run_with_prompts(request, pipeline, *args, **kwargs):
    """Keep the database client out of worker threads and prompts out of API payloads."""
    db = getattr(request.app.state, "db", None)
    if db is None or (mongodb_environment() == "production" and _session.get() is None):
        return await run_in_threadpool(pipeline, *args, **kwargs)
    pending = []
    token = _pending.set(pending)
    references = _references.set({}) if _references.get() is None else None
    try:
        result = await run_in_threadpool(pipeline, *args, **kwargs)
    finally:
        _pending.reset(token)
        if references is not None:
            _references.reset(references)
    try:
        with timeout(3):
            for name, document in pending:
                await db[name].update_one(
                    {"kind": "generated", "job_key": document["job_key"], "item_key": document["item_key"]},
                    {"$setOnInsert": document}, upsert=True,
                )
    except PyMongoError as exc:
        logger.warning("Prompt save failed for %s (%s)", name, type(exc).__name__)
    return result
