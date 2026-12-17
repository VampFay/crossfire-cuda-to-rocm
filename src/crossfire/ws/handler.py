"""
WebSocket handler for live job status updates.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

from crossfire.config import settings
from crossfire.middleware.basic_auth import verify_basic_auth_header

router = APIRouter()

# Per-job subscriber sets
_subscribers: dict[str, set[WebSocket]] = {}

# Redis Pub/Sub bridge for worker -> API WebSocket fan-out
_INSTANCE_ID = uuid.uuid4().hex
_WS_CHANNEL_PREFIX = "crossfire:ws:"
_pub_redis = None
_pubsub_task: asyncio.Task | None = None
_redis_retry_after: float = 0.0
_REDIS_COOLDOWN_SECONDS = 30.0


async def _deliver_local(job_id: str, msg: dict) -> None:
    """Send a JSON message to all local WebSocket subscribers for job_id."""
    subscribers = list(_subscribers.get(job_id, ()))
    if not subscribers:
        return

    dead: list[WebSocket] = []
    for ws in subscribers:
        try:
            await ws.send_json(msg)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Failed to send WS message: {e}")
            dead.append(ws)

    if dead and job_id in _subscribers:
        for ws in dead:
            _subscribers[job_id].discard(ws)
        if not _subscribers[job_id]:
            del _subscribers[job_id]


async def _get_pub_redis():
    """Return an async Redis client for publishing, or None if unavailable."""
    global _pub_redis, _redis_retry_after

    now = time.monotonic()
    if _pub_redis is None and now < _redis_retry_after:
        return None

    if _pub_redis is not None:
        return _pub_redis

    try:
        import redis.asyncio as aioredis

        client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=1.0,
        )
        await client.ping()
        _pub_redis = client
        return _pub_redis
    except Exception as e:  # noqa: BLE001
        logger.debug(f"WS Redis pubsub unavailable ({e}), using in-memory fallback")
        _redis_retry_after = now + _REDIS_COOLDOWN_SECONDS
        return None


async def _pubsub_listener() -> None:
    """Subscribe to crossfire:ws:* on Redis and forward worker events to local WS clients."""
    try:
        import redis.asyncio as aioredis
    except ImportError:
        return

    sub_client = None
    pubsub = None
    try:
        sub_client = aioredis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.5,
        )
        await sub_client.ping()
        pubsub = sub_client.pubsub()
        await pubsub.psubscribe(f"{_WS_CHANNEL_PREFIX}*")
        logger.info("WebSocket Redis Pub/Sub bridge started")

        async for message in pubsub.listen():
            if message.get("type") != "pmessage":
                continue
            raw_data = message.get("data")
            if not isinstance(raw_data, str):
                continue
            try:
                envelope = json.loads(raw_data)
            except json.JSONDecodeError:
                continue
            if envelope.get("origin") == _INSTANCE_ID:
                continue
            msg = envelope.get("msg")
            if not isinstance(msg, dict):
                continue
            job_id = msg.get("job_id")
            if isinstance(job_id, str) and job_id:
                await _deliver_local(job_id, msg)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        logger.debug(f"WS Redis Pub/Sub listener stopped ({e}), using in-memory fallback")
    finally:
        if pubsub is not None:
            with contextlib.suppress(Exception):
                await pubsub.aclose()
        if sub_client is not None:
            with contextlib.suppress(Exception):
                await sub_client.aclose()


async def start_ws_pubsub() -> None:
    """Start the background Redis Pub/Sub listener if Redis is available."""
    global _pubsub_task
    if _pubsub_task is not None and not _pubsub_task.done():
        return
    try:
        import redis.asyncio  # noqa: F401
    except ImportError:
        return
    _pubsub_task = asyncio.create_task(_pubsub_listener())


async def stop_ws_pubsub() -> None:
    """Stop the background Redis Pub/Sub listener and close publisher client."""
    global _pubsub_task, _pub_redis
    if _pubsub_task is not None:
        _pubsub_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await _pubsub_task
        _pubsub_task = None
    if _pub_redis is not None:
        with contextlib.suppress(Exception):
            await _pub_redis.aclose()
        _pub_redis = None


@router.websocket("/ws/jobs/{job_id}")
async def job_websocket(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint for live job status updates.

    Client connects to /ws/jobs/{job_id} and receives JSON messages:
        {"type": "status", "job_id": "...", "data": {"status": "translating", "iteration": 1}}
        {"type": "log", "job_id": "...", "data": {"message": "Compiling..."}}
        {"type": "result", "job_id": "...", "data": {...full result...}}
        {"type": "error", "job_id": "...", "data": {"message": "..."}}
    """
    if not verify_basic_auth_header(websocket.headers.get("authorization")):
        await websocket.close(code=1008)
        return

    await websocket.accept()
    logger.info(f"WebSocket connected: job_id={job_id}")

    if job_id not in _subscribers:
        _subscribers[job_id] = set()
    _subscribers[job_id].add(websocket)

    try:
        while True:
            # Keep connection open; client can also send messages if needed
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                logger.debug(f"WS recv {job_id}: {msg}")
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: job_id={job_id}")
    finally:
        if job_id in _subscribers:
            _subscribers[job_id].discard(websocket)
            if not _subscribers[job_id]:
                del _subscribers[job_id]


async def broadcast(job_id: str, message_type: str, data: dict):
    """Broadcast a message to local subscribers and publish to Redis Pub/Sub if available."""
    msg = {
        "type": message_type,
        "job_id": job_id,
        "data": data,
        "timestamp": datetime.now(UTC).isoformat(),
    }

    await _deliver_local(job_id, msg)

    pub_client = await _get_pub_redis()
    if pub_client is not None:
        try:
            envelope = json.dumps({"origin": _INSTANCE_ID, "msg": msg})
            await pub_client.publish(f"{_WS_CHANNEL_PREFIX}{job_id}", envelope)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"WS Redis publish failed ({e}), local delivery used")
