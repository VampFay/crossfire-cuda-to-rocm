"""Security hardening regression tests for Worker C fixes."""
from __future__ import annotations

import asyncio
import base64
import json
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from loguru import logger
from starlette.websockets import WebSocketDisconnect

from crossfire.jobs.store import JobStore, get_job_store
from crossfire.main import app
from crossfire.memory.store import TranslationMemory, _normalize_source
from crossfire.middleware.basic_auth import BasicAuthMiddleware
from crossfire.middleware.rate_limit import RateLimitMiddleware
from crossfire.middleware.size_limit import RequestSizeLimitMiddleware
from crossfire.schemas import (
    DiffResult,
    JobStatus,
    TranslationResult,
    VerificationLevel,
)
from crossfire.utils import repo_cloner
from crossfire.ws import handler as ws_handler


def _clear_app_rate_limit_buckets() -> None:
    """Reset RateLimitMiddleware buckets on the global app between tests."""
    stack = app.middleware_stack
    while stack is not None:
        if isinstance(stack, RateLimitMiddleware):
            stack._buckets.clear()
        stack = getattr(stack, "app", None)


@pytest.fixture(autouse=True)
def _reset_rate_limits(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_API", "true")
    _clear_app_rate_limit_buckets()
    yield
    _clear_app_rate_limit_buckets()


def _basic_header(user: str, password: str) -> dict[str, str]:
    token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


# ============================================================
# 1. Repo cloner hardening
# ============================================================


class TestRepoClonerHardening:
    """Validate strict owner/repo validation, git hardening, symlink & pattern checks."""

    @pytest.mark.parametrize(
        "bad_url",
        [
            "https://github.com/../etc/passwd",
            "https://github.com/owner/../repo",
            "https://github.com/owner/a..b.git",
            "https://github.com/bad;cmd/repo",
            "https://github.com/owner/bad$repo",
            "https://github.com/./repo",
            "../secret",
            "owner/..",
            "https://evil.com/github.com/owner/repo",
        ],
    )
    def test_parse_github_url_rejects_traversal_and_invalid_segments(self, bad_url: str) -> None:
        with pytest.raises(ValueError):
            repo_cloner.parse_github_url(bad_url)

    @pytest.mark.asyncio
    async def test_clone_repo_rejects_invalid_owner_or_repo(self) -> None:
        with pytest.raises(ValueError):
            await repo_cloner.clone_repo("..", "repo")
        with pytest.raises(ValueError):
            await repo_cloner.clone_repo("owner", "a..b")
        with pytest.raises(ValueError):
            await repo_cloner.clone_repo("owner;id", "repo")

    @pytest.mark.asyncio
    async def test_clone_repo_uses_symlinks_false_and_kills_pg_on_timeout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        killed: list[tuple[int, int]] = []

        class FakeProc:
            pid = 42424
            returncode = -9

            async def communicate(self):
                await asyncio.sleep(5)
                return b"", b""

            async def wait(self):
                return -9

        async def fake_exec(*cmd, **kwargs):
            captured["cmd"] = list(cmd)
            captured["kwargs"] = kwargs
            return FakeProc()

        async def fake_wait_for(coro, timeout):
            # Cancel coroutine and raise TimeoutError immediately
            coro.close()
            raise TimeoutError()

        monkeypatch.setattr(repo_cloner.asyncio, "create_subprocess_exec", fake_exec)
        monkeypatch.setattr(repo_cloner.asyncio, "wait_for", fake_wait_for)
        monkeypatch.setattr(repo_cloner.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

        with pytest.raises(RuntimeError, match="timed out"):
            await repo_cloner.clone_repo("octocat", "hello-world", target_dir=tmp_path)

        cmd = captured["cmd"]
        assert isinstance(cmd, list)
        assert "-c" in cmd
        idx = cmd.index("-c")
        assert cmd[idx + 1] == "core.symlinks=false"
        assert "--filter=blob:limit=100k" in cmd
        assert "--" in cmd
        assert captured["kwargs"]["start_new_session"] is True
        assert killed == [(42424, signal.SIGKILL)]

    @pytest.mark.asyncio
    async def test_clone_repo_enforces_cloned_dir_byte_cap_and_cleans_up(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        assert repo_cloner.MAX_CLONED_DIR_BYTES == 50 * 1024 * 1024

        target_parent = tmp_path / "clones"
        clone_dir = target_parent / "huge-repo"

        class FakeProc:
            pid = 51515
            returncode = 0

            async def communicate(self):
                clone_dir.mkdir(parents=True, exist_ok=True)
                (clone_dir / "big_asset.bin").write_bytes(b"x" * 2048)
                return b"", b""

            async def wait(self):
                return 0

        async def fake_exec(*cmd, **kwargs):
            assert "--filter=blob:limit=100k" in cmd
            return FakeProc()

        monkeypatch.setattr(repo_cloner.asyncio, "create_subprocess_exec", fake_exec)

        with pytest.raises(ValueError, match="MAX_CLONED_DIR_BYTES"):
            await repo_cloner.clone_repo(
                "octocat",
                "huge-repo",
                target_dir=target_parent,
                max_cloned_dir_bytes=1024,
            )

        assert not clone_dir.exists()

    @pytest.mark.asyncio
    async def test_clone_repo_live_watcher_kills_oversized_in_progress_clone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        target_parent = tmp_path / "live_clones"
        clone_dir = target_parent / "streaming-big-repo"
        killed: list[tuple[int, int]] = []
        proc_killed = asyncio.Event()

        class StreamingFakeProc:
            pid = 61616
            returncode = None

            async def communicate(self):
                clone_dir.mkdir(parents=True, exist_ok=True)
                (clone_dir / "oversized.bin").write_bytes(b"y" * 4096)
                await asyncio.wait_for(proc_killed.wait(), timeout=2.0)
                self.returncode = -9
                return b"", b""

            async def wait(self):
                return -9

        async def fake_exec(*cmd, **kwargs):
            return StreamingFakeProc()

        def fake_killpg(pid: int, sig: int) -> None:
            killed.append((pid, sig))
            proc_killed.set()

        monkeypatch.setattr(repo_cloner.asyncio, "create_subprocess_exec", fake_exec)
        monkeypatch.setattr(repo_cloner.os, "killpg", fake_killpg)

        with pytest.raises(ValueError, match="MAX_CLONED_DIR_BYTES"):
            await repo_cloner.clone_repo(
                "octocat",
                "streaming-big-repo",
                target_dir=target_parent,
                max_cloned_dir_bytes=1024,
                size_poll_interval=0.01,
            )

        assert killed == [(61616, signal.SIGKILL)]
        assert not clone_dir.exists()

    def test_find_cuda_files_rejects_bad_patterns_and_skips_symlinks(self, tmp_path: Path) -> None:
        repo_dir = tmp_path / "repo"
        repo_dir.mkdir()
        outside_file = tmp_path / "secret.cu"
        outside_file.write_text("__global__ void secret() {}")

        good_file = repo_dir / "kernel.cu"
        good_file.write_text("__global__ void ok() {}")

        symlink_file = repo_dir / "link.cu"
        symlink_file.symlink_to(outside_file)

        # Symlinked directory pointing outside repo
        outside_dir = tmp_path / "outside_dir"
        outside_dir.mkdir()
        (outside_dir / "escape.cu").write_text("__global__ void escape() {}")
        (repo_dir / "linked_dir").symlink_to(outside_dir)

        with pytest.raises(ValueError):
            repo_cloner.find_cuda_files(repo_dir, "../**/*.cu")
        with pytest.raises(ValueError):
            repo_cloner.find_cuda_files(repo_dir, "/etc/*.cu")

        found = repo_cloner.find_cuda_files(repo_dir, "**/*.cu")
        assert found == [good_file]

    def test_translate_repo_cleans_up_temp_dir_in_finally(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        temp_parent = tmp_path / "crossfire_repo_abc123"
        clone_dir = temp_parent / "demo"
        clone_dir.mkdir(parents=True)
        (clone_dir / "k.cu").write_text("__global__ void k() {}")

        async def fake_fetch(repo_url: str, file_pattern: str = "**/*.cu") -> dict:
            return {
                "owner": "octocat",
                "repo": "demo",
                "clone_path": str(clone_dir),
                "file_count": 1,
                "files": [
                    {
                        "path": "k.cu",
                        "filename": "k.cu",
                        "size_bytes": 20,
                        "source": "__global__ void k() {}",
                    }
                ],
            }

        async def failing_run_agent(**kwargs):
            raise RuntimeError("boom internal secret")

        monkeypatch.setattr(repo_cloner, "fetch_repo_contents", fake_fetch)
        monkeypatch.setattr("crossfire.agents.graph.run_agent", failing_run_agent)
        # Force RQ failure path so inline run_agent runs
        monkeypatch.setattr("crossfire.config.settings.redis_url", "redis://127.0.0.1:1/0")

        client = TestClient(app)
        resp = client.post(
            "/api/translate-repo",
            json={"repo_url": "octocat/demo", "file_pattern": "**/*.cu"},
        )
        assert resp.status_code == 500
        assert "boom internal secret" not in resp.text
        assert not temp_parent.exists()


# ============================================================
# 2. Middleware, Auth, Order, Body Size, 500 Error Hiding
# ============================================================


class TestMiddlewareHardening:
    """Validate BasicAuth, RateLimit, SizeLimit, and middleware execution order."""

    def test_basic_auth_returns_401_and_200_and_sanitizes_crlf_logs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "alice")
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "wonderland")

        logged_messages: list[str] = []
        sink_id = logger.add(lambda msg: logged_messages.append(msg.record["message"]))
        try:
            client = TestClient(app)
            assert client.get("/health").status_code == 200
            assert client.get("/api/jobs").status_code == 401

            bad_resp = client.get(
                "/api/jobs",
                headers=_basic_header("bob\r\nFAKE LOG ENTRY", "wrong"),
            )
            assert bad_resp.status_code == 401

            ok_resp = client.get(
                "/api/jobs",
                headers=_basic_header("alice", "wonderland"),
            )
            assert ok_resp.status_code == 200

            assert any("Auth failed for username:" in m for m in logged_messages)
            for msg in logged_messages:
                if "Auth failed for username:" in msg:
                    assert "\n" not in msg
                    assert "\r" not in msg
        finally:
            logger.remove(sink_id)

    def test_rate_limit_ignores_spoofed_xff_by_default_and_respects_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini = FastAPI()

        @mini.get("/ping")
        async def ping():
            return {"ok": True}

        mini.add_middleware(RateLimitMiddleware, requests_per_minute=60, burst=2)
        client = TestClient(mini)

        monkeypatch.delenv("TRUST_PROXY_HEADERS", raising=False)
        assert client.get("/ping", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert client.get("/ping", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200
        # Third request from a different spoofed XFF still hits the same testclient bucket
        assert client.get("/ping", headers={"X-Forwarded-For": "3.3.3.3"}).status_code == 429

        # Now enable proxy header trust on a fresh app
        mini2 = FastAPI()

        @mini2.get("/ping")
        async def ping2():
            return {"ok": True}

        mini2.add_middleware(RateLimitMiddleware, requests_per_minute=60, burst=1)
        client2 = TestClient(mini2)
        monkeypatch.setenv("TRUST_PROXY_HEADERS", "true")
        assert client2.get("/ping", headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 200
        assert client2.get("/ping", headers={"X-Forwarded-For": "10.0.0.2"}).status_code == 200
        assert client2.get("/ping", headers={"X-Forwarded-For": "10.0.0.1"}).status_code == 429

    def test_rate_limit_bounds_buckets_memory_and_evicts_stale(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mini = FastAPI()

        @mini.get("/ping")
        async def ping():
            return {"ok": True}

        middleware = RateLimitMiddleware(
            mini,
            requests_per_minute=60,
            burst=5,
            max_buckets=3,
            bucket_ttl_seconds=10.0,
            trust_proxy_headers=True,
        )
        mini.add_middleware(
            RateLimitMiddleware,
            requests_per_minute=60,
            burst=5,
            max_buckets=3,
            bucket_ttl_seconds=10.0,
            trust_proxy_headers=True,
        )
        _ = middleware  # sanity check constructor signature
        client = TestClient(mini)

        now = 1000.0
        monkeypatch.setattr("crossfire.middleware.rate_limit.time.time", lambda: now)
        for ip in ("1.1.1.1", "1.1.1.2", "1.1.1.3", "1.1.1.4", "1.1.1.5"):
            assert client.get("/ping", headers={"X-Forwarded-For": ip}).status_code == 200

        # Inspect internal middleware instance
        rl = mini.middleware_stack
        while rl is not None and not isinstance(rl, RateLimitMiddleware):
            rl = getattr(rl, "app", None)
        assert isinstance(rl, RateLimitMiddleware)
        assert len(rl._buckets) <= 3

        # Advance time past TTL and make one request — stale entries should prune
        now = 1020.0
        assert client.get("/ping", headers={"X-Forwarded-For": "1.1.1.9"}).status_code == 200
        assert "1.1.1.9" in rl._buckets
        assert len(rl._buckets) == 1

    def test_middleware_order_rate_limit_runs_outside_basic_auth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exhausting rate limit must return 429 before BasicAuth returns 401."""
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "admin")
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "secret")

        test_app = FastAPI()

        @test_app.get("/protected")
        async def protected():
            return {"ok": True}

        test_app.add_middleware(BasicAuthMiddleware)
        test_app.add_middleware(RateLimitMiddleware, requests_per_minute=60, burst=2)
        client = TestClient(test_app)

        assert client.get("/protected").status_code == 401
        assert client.get("/protected").status_code == 401
        # 3rd request hits RateLimitMiddleware first -> 429, proving BasicAuth is inside RateLimit
        assert client.get("/protected").status_code == 429

    def test_app_middleware_order_matches_lifo_requirement(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify on the real app that RateLimit runs outside BasicAuth."""
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "admin")
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "secret")
        client = TestClient(app)

        statuses = [client.get("/api/jobs").status_code for _ in range(105)]
        assert statuses[0] == 401
        assert statuses[-1] == 429

    def test_request_body_size_limit_rejects_oversized_payload(self) -> None:
        mini = FastAPI()

        @mini.post("/upload")
        async def upload(payload: dict):
            return {"size": len(json.dumps(payload))}

        mini.add_middleware(RequestSizeLimitMiddleware, max_body_bytes=128)
        client = TestClient(mini)

        small = client.post("/upload", json={"a": "x" * 10})
        assert small.status_code == 200

        big = client.post("/upload", json={"a": "x" * 500})
        assert big.status_code == 413
        assert big.json() == {"detail": "Request body too large"}

        # Streaming body without Content-Length
        def chunked_gen():
            yield b'{"a":"'
            yield b"x" * 300
            yield b'"}'

        stream_resp = client.post(
            "/upload",
            content=chunked_gen(),
            headers={"Content-Type": "application/json"},
        )
        assert stream_resp.status_code == 413

    def test_unhandled_exception_does_not_leak_internal_details(self) -> None:
        from crossfire.main import unhandled_exception_handler

        dummy_request = SimpleNamespace(url="/boom")
        resp = asyncio.run(unhandled_exception_handler(dummy_request, RuntimeError("db password=123")))
        assert resp.status_code == 500
        body = json.loads(resp.body.decode())
        assert body == {"detail": "Internal server error"}


# ============================================================
# 3. WebSocket auth, snapshot iteration, Redis pub/sub bridge
# ============================================================


class TestWebSocketHardening:
    """Verify WebSocket Basic Auth, safe subscriber iteration, and Redis Pub/Sub bridge."""

    def test_ws_requires_basic_auth_when_enabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "wsuser")
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "wspass")
        client = TestClient(app)

        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect("/ws/jobs/job-auth-1"),
        ):
            pass

        with client.websocket_connect(
            "/ws/jobs/job-auth-1",
            headers=_basic_header("wsuser", "wspass"),
        ) as ws:
            ws.send_text('{"ping": true}')

    @pytest.mark.asyncio
    async def test_broadcast_iterates_snapshot_when_subscriber_disconnects(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws_handler._subscribers.clear()
        monkeypatch.setattr(ws_handler, "_get_pub_redis", AsyncMock(return_value=None))

        received: list[dict] = []

        class GoodWS:
            async def send_json(self, msg: dict) -> None:
                received.append(msg)

        class DisconnectingWS:
            async def send_json(self, msg: dict) -> None:
                # Mutate _subscribers mid-iteration!
                ws_handler._subscribers["job-snap"].discard(self)  # type: ignore[arg-type]
                raise RuntimeError("socket closed")

        good = GoodWS()
        bad = DisconnectingWS()
        ws_handler._subscribers["job-snap"] = {bad, good}  # type: ignore[assignment]

        await ws_handler.broadcast("job-snap", "status", {"state": "running"})
        assert len(received) == 1
        assert received[0]["data"]["state"] == "running"
        ws_handler._subscribers.clear()

    @pytest.mark.asyncio
    async def test_broadcast_publishes_to_redis_when_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws_handler._subscribers.clear()
        fake_pub = AsyncMock()
        monkeypatch.setattr(ws_handler, "_get_pub_redis", AsyncMock(return_value=fake_pub))

        await ws_handler.broadcast("job-pub-1", "status", {"state": "compiling"})
        fake_pub.publish.assert_awaited_once()
        channel, payload_raw = fake_pub.publish.call_args.args
        assert channel == "crossfire:ws:job-pub-1"
        payload = json.loads(payload_raw)
        assert payload["origin"] == ws_handler._INSTANCE_ID
        assert payload["msg"]["data"] == {"state": "compiling"}


# ============================================================
# 4. Routers: stream validation, queued job persistence, jobs/stats
# ============================================================


class TestRouterHardening:
    """Validate stream input validation, translate queued persistence, and jobs/stats."""

    def test_stream_rejects_invalid_filename_and_oversized_query(self) -> None:
        client = TestClient(app)

        bad_fn = client.get(
            "/api/stream/translate",
            params={"source": "__global__ void k(){}", "filename": "../evil.cu"},
        )
        assert bad_fn.status_code == 422

        bad_sep = client.get(
            "/api/stream/translate",
            params={"source": "__global__ void k(){}", "filename": "dir/kernel.cu"},
        )
        assert bad_sep.status_code == 422

        oversized = client.get(
            "/api/stream/translate",
            params={"source": "a" * 40_000, "filename": "ok.cu"},
        )
        assert oversized.status_code == 422

    def test_post_translate_persists_queued_job_immediately_and_drops_sse_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = get_job_store()
        store.clear()

        # Prevent background task from overwriting QUEUED before GET runs
        monkeypatch.setattr(
            "fastapi.BackgroundTasks.add_task",
            lambda self, func, *args, **kwargs: None,
        )
        monkeypatch.setattr("crossfire.config.settings.redis_url", "redis://127.0.0.1:1/0")

        client = TestClient(app)
        resp = client.post(
            "/api/translate",
            json={"cuda_source": "__global__ void k() {}", "filename": "k.cu"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "sse_url" not in body
        job_id = body["job_id"]

        job_resp = client.get(f"/api/jobs/{job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["job_id"] == job_id
        assert job_data["status"] == "queued"

    def test_jobs_stats_returns_median_max_error_and_median_latency_ms(self) -> None:
        store = get_job_store()
        store.clear()

        store.set(
            "j1",
            TranslationResult(
                job_id="j1",
                status=JobStatus.DONE,
                verification_level=VerificationLevel.TEST_VERIFIED,
                cuda_source="k1",
                total_latency_ms=100,
                diff=DiffResult(success=True, max_abs_error=1e-6),
            ),
        )
        store.set(
            "j2",
            TranslationResult(
                job_id="j2",
                status=JobStatus.DONE,
                verification_level=VerificationLevel.TEST_VERIFIED,
                cuda_source="k2",
                total_latency_ms=300,
                diff=DiffResult(success=True, max_abs_error=3e-6),
            ),
        )
        store.set(
            "j3",
            TranslationResult(
                job_id="j3",
                status=JobStatus.DONE,
                verification_level=VerificationLevel.DIFFERENTIALLY_VERIFIED,
                cuda_source="k3",
                total_latency_ms=900,
                diff=DiffResult(success=True, max_abs_error=5e-6),
            ),
        )

        client = TestClient(app)
        resp = client.get("/api/jobs/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_jobs"] == 3
        assert data["median_max_error"] == pytest.approx(3e-6)
        assert data["median_latency_ms"] == pytest.approx(300.0)


# ============================================================
# 5. JobStore async Redis + SCAN (no KEYS)
# ============================================================


class TestJobStoreAsyncScan:
    """Verify JobStore uses redis.asyncio + scan_iter and never calls KEYS."""

    @pytest.mark.asyncio
    async def test_job_store_uses_scan_iter_never_keys(self) -> None:
        class FakeAsyncRedis:
            def __init__(self) -> None:
                self.data: dict[str, str] = {}
                self.keys_called = False
                self.scan_calls = 0

            async def keys(self, *args, **kwargs):
                self.keys_called = True
                raise AssertionError("KEYS must not be called")

            async def setex(self, key: str, ttl: int, val: str) -> None:
                self.data[key] = val

            async def get(self, key: str) -> str | None:
                return self.data.get(key)

            async def delete(self, *keys: str) -> int:
                removed = 0
                for k in keys:
                    if k in self.data:
                        del self.data[k]
                        removed += 1
                return removed

            async def scan_iter(self, match: str = "*", count: int = 100):
                self.scan_calls += 1
                prefix = match.rstrip("*")
                for k in list(self.data):
                    if k.startswith(prefix):
                        yield k

        store = JobStore.__new__(JobStore)
        store._memory = {}
        store._lock = __import__("threading").Lock()
        store._sync_redis = None
        store._pool = None
        fake_redis = FakeAsyncRedis()
        store._redis = fake_redis
        store._use_redis = True

        r1 = TranslationResult(job_id="a1", status=JobStatus.DONE, cuda_source="a")
        r2 = TranslationResult(job_id="a2", status=JobStatus.QUEUED, cuda_source="b")
        await store.aset("a1", r1)
        await store.aset("a2", r2)

        assert (await store.aget("a1")).job_id == "a1"
        assert await store.acount() == 2
        listed = await store.alist(limit=10)
        assert {j.job_id for j in listed} == {"a1", "a2"}
        assert await store.aclear() == 2
        assert await store.acount() == 0
        assert fake_redis.keys_called is False
        assert fake_redis.scan_calls >= 3


# ============================================================
# 6. TranslationMemory normalization & hit-weighted stats
# ============================================================


class TestMemoryStoreHardening:
    """Verify comment normalization preserves string literals and stats weight by hits."""

    def test_normalize_preserves_slashes_inside_string_literals(self) -> None:
        src = (
            'const char* url = "https://rocm.docs.amd.com/path"; // trailing comment\n'
            'const char* blk = "/* not a comment */"; /* real comment */\n'
            'const char* esc = "escaped \\" // still string";\n'
        )
        normalized = _normalize_source(src)
        assert "https://rocm.docs.amd.com/path" in normalized
        assert "/* not a comment */" in normalized
        assert 'escaped \\" // still string' in normalized
        assert "trailing comment" not in normalized
        assert "real comment" not in normalized

    def test_stats_weights_tokens_and_cost_by_hit_count(self, tmp_path: Path) -> None:
        mem = TranslationMemory(db_path=str(tmp_path / "mem.db"))
        mem.store(
            cuda_source="__global__ void a() {}",
            rocm_source="__global__ void a() {}",
            tokens_used=100,
            cost_usd=0.25,
            latency_ms=50,
        )
        mem.store(
            cuda_source="__global__ void b() {}",
            rocm_source="__global__ void b() {}",
            tokens_used=400,
            cost_usd=1.0,
            latency_ms=150,
        )

        # Zero hits -> zero saved
        s0 = mem.stats()
        assert s0["total_hits"] == 0
        assert s0["total_tokens_saved"] == 0
        assert s0["total_cost_saved_usd"] == 0.0

        # 3 hits on 'a', 1 hit on 'b' -> 3*100 + 1*400 = 700 tokens, 3*0.25 + 1*1.0 = 1.75
        for _ in range(3):
            assert mem.lookup("__global__ void a() {}") is not None
        assert mem.lookup("__global__ void b() {}") is not None

        s1 = mem.stats()
        assert s1["total_entries"] == 2
        assert s1["total_hits"] == 4
        assert s1["total_tokens_saved"] == 700
        assert s1["total_cost_saved_usd"] == pytest.approx(1.75)

    def test_default_db_path_uses_cache_or_env_and_never_site_packages(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from crossfire.config import settings
        from crossfire.memory.store import default_translation_memory_path

        monkeypatch.delenv("CROSSFIRE_DATA_DIR", raising=False)
        monkeypatch.setattr(settings, "crossfire_data_dir", "")

        default_path = default_translation_memory_path()
        assert "site-packages" not in default_path.parts
        assert default_path == Path.home() / ".cache" / "crossfire" / "translation_memory.db"

        override_dir = tmp_path / "nested_cache" / "crossfire_data"
        monkeypatch.setenv("CROSSFIRE_DATA_DIR", str(override_dir))
        mem = TranslationMemory()
        assert Path(mem.db_path) == override_dir / "translation_memory.db"
        assert Path(mem.db_path).exists()
        assert "site-packages" not in Path(mem.db_path).parts


# ============================================================
# 7. UI XSS & stats wiring regression checks
# ============================================================


class TestUIHardening:
    """Verify index.html removes dead code / duplicate cells, wires stats, and escapes XSS."""

    def test_ui_html_security_and_stats_wiring(self) -> None:
        html_path = (
            Path(__file__).resolve().parent.parent.parent / "src" / "crossfire" / "ui" / "index.html"
        )
        html = html_path.read_text()

        assert "connectWS" not in html
        assert "median_max_error" in html
        assert "median_latency_ms" in html
        # Duplicate cell removed — model_used should only appear once in iter-grid
        assert html.count("it.model_used") == 1
        # Untrusted values must be escaped or set via textContent
        assert "escapeHtml(e.message)" in html
        assert "escapeHtml(a.gpu_model" in html
        assert "escapeHtml(a.rocm_version" in html
        assert "escapeHtml(a.hipcc_version" in html
        assert "escapeHtml(d.mismatched_keys" in html
        assert "createTextNode" in html


# ============================================================
# 8. Pre-release hardening: partial auth, repo caps, include_dirs
# ============================================================


class TestPreReleaseHardeningW5:
    """Verify partial auth fails closed, repo cloner caps hold, and include_dirs are validated."""

    def test_partial_basic_auth_fails_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from crossfire.middleware.basic_auth import (
            is_basic_auth_enabled,
            verify_basic_auth_header,
        )

        # User set without password -> fail closed everywhere
        monkeypatch.setenv("DEMO_BASIC_AUTH_USER", "only_user")
        monkeypatch.delenv("DEMO_BASIC_AUTH_PASS", raising=False)
        assert is_basic_auth_enabled() is True
        assert verify_basic_auth_header(_basic_header("only_user", "")["Authorization"]) is False

        mini = FastAPI()

        @mini.get("/ping")
        async def ping():
            return {"ok": True}

        mini.add_middleware(BasicAuthMiddleware)
        with pytest.raises(RuntimeError, match="Partial Basic Auth"):
            TestClient(mini).get("/ping")

        # Password set without user -> also fails closed
        monkeypatch.delenv("DEMO_BASIC_AUTH_USER", raising=False)
        monkeypatch.setenv("DEMO_BASIC_AUTH_PASS", "only_pass")
        assert is_basic_auth_enabled() is True
        assert verify_basic_auth_header(_basic_header("", "only_pass")["Authorization"]) is False
        with pytest.raises(RuntimeError, match="Partial Basic Auth"):
            TestClient(mini).get("/ping")

    def test_allow_stub_sandbox_alone_does_not_bypass_auth(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DEMO_BASIC_AUTH_USER", raising=False)
        monkeypatch.delenv("DEMO_BASIC_AUTH_PASS", raising=False)
        monkeypatch.setenv("ALLOW_STUB_SANDBOX", "true")
        monkeypatch.delenv("ALLOW_UNAUTHENTICATED_API", raising=False)

        mini = FastAPI()

        @mini.get("/health")
        async def health():
            return {"ok": True}

        @mini.get("/api/jobs")
        async def list_jobs():
            return []

        mini.add_middleware(BasicAuthMiddleware)
        client = TestClient(mini)
        assert client.get("/health").status_code == 200
        # ALLOW_STUB_SANDBOX=true alone must still return 401
        assert client.get("/api/jobs").status_code == 401

        monkeypatch.setenv("ALLOW_UNAUTHENTICATED_API", "true")
        assert client.get("/api/jobs").status_code == 200

    def test_repo_cloner_enforces_file_count_and_total_bytes_caps(self, tmp_path: Path) -> None:
        assert repo_cloner.MAX_REPO_FILES == 200
        assert repo_cloner.MAX_TOTAL_SOURCE_BYTES == 10 * 1024 * 1024

        repo_dir = tmp_path / "big_repo"
        repo_dir.mkdir()
        for idx in range(205):
            (repo_dir / f"kernel_{idx:03d}.cu").write_text("__global__ void k() {}\n")

        capped = repo_cloner.find_cuda_files(repo_dir, "**/*.cu")
        assert len(capped) == 200

        byte_repo = tmp_path / "byte_repo"
        byte_repo.mkdir()
        for idx in range(5):
            (byte_repo / f"chunk_{idx}.cu").write_bytes(b"a" * 60)

        byte_capped = repo_cloner.find_cuda_files(byte_repo, "**/*.cu", max_total_bytes=150)
        assert len(byte_capped) == 2
        assert sum(p.stat().st_size for p in byte_capped) <= 150

    @pytest.mark.asyncio
    async def test_sandbox_compile_rejects_arbitrary_and_cross_job_include_dirs(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from crossfire.sandbox.compiler import SandboxClient

        job_a_work = tmp_path / "job_a_work"
        job_a_work.mkdir()
        job_a_repo = tmp_path / "job_a_repo"
        job_a_inc = job_a_repo / "include"
        job_a_inc.mkdir(parents=True)

        # Sibling directory under /tmp (simulating another job's directory)
        job_b_inc = tmp_path / "job_b_repo" / "include"
        job_b_inc.mkdir(parents=True)

        client = SandboxClient(sandbox_workdir=str(job_a_work))

        with pytest.raises(ValueError, match="outside permitted"):
            await client.compile("__global__ void k() {}", include_dirs=["/etc"])

        with pytest.raises(ValueError, match="does not exist"):
            await client.compile("__global__ void k() {}", include_dirs=["/nonexistent_cf_dir_999"])

        # Sibling /tmp directory outside job_a_work and allowed_include_roots MUST be rejected
        with pytest.raises(ValueError, match="outside permitted"):
            await client.compile(
                "__global__ void k() {}",
                include_dirs=[str(job_b_inc)],
                allowed_include_roots=[str(job_a_repo)],
            )

        # A file rather than a directory must be rejected
        not_a_dir = job_a_repo / "header.cuh"
        not_a_dir.write_text("#pragma once\n")
        with pytest.raises(ValueError, match="not a directory"):
            await client.compile(
                "__global__ void k() {}",
                include_dirs=[str(not_a_dir)],
                allowed_include_roots=[str(job_a_repo)],
            )

        # Symlink inside job_a_repo pointing to sibling job_b or /etc must be rejected
        escape_link = job_a_repo / "escape_inc"
        escape_link.symlink_to("/etc")
        with pytest.raises(ValueError, match="outside permitted"):
            await client.compile(
                "__global__ void k() {}",
                include_dirs=[str(escape_link)],
                allowed_include_roots=[str(job_a_repo)],
            )

        # Explicit allowed_include_roots (current job's repo) passes validation cleanly
        monkeypatch.setenv("ALLOW_STUB_SANDBOX", "true")
        res = await client.compile(
            "__global__ void k() {}",
            include_dirs=[str(job_a_inc)],
            allowed_include_roots=[str(job_a_repo)],
        )
        assert res.success is False
        assert "STUB MODE" in (res.errors or "")

        # Directory inside client.sandbox_workdir also passes validation cleanly
        work_inc = job_a_work / "headers"
        work_inc.mkdir()
        res2 = await client.compile(
            "__global__ void k() {}",
            include_dirs=[str(work_inc)],
        )
        assert res2.success is False
        assert "STUB MODE" in (res2.errors or "")

    def test_translate_repo_rq_enqueue_snapshots_headers_and_translate_task_forwards_roots(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import sys

        from crossfire.config import settings
        from crossfire.jobs import translate_task as task_mod
        from crossfire.schemas import TranslationResult as TResult

        sandbox_work = tmp_path / "sandbox_work"
        sandbox_work.mkdir()
        monkeypatch.setattr(settings, "sandbox_workdir", str(sandbox_work))

        temp_parent = tmp_path / "crossfire_repo_rq123"
        clone_dir = temp_parent / "proj"
        inc_dir = clone_dir / "include"
        inc_dir.mkdir(parents=True)
        (inc_dir / "helper.cuh").write_text("__device__ int add1(int x) { return x + 1; }\n")
        (clone_dir / "a.cu").write_text('#include "include/helper.cuh"\n__global__ void a() {}\n')
        (clone_dir / "b.cu").write_text('#include "include/helper.cuh"\n__global__ void b() {}\n')

        async def fake_fetch(repo_url: str, file_pattern: str = "**/*.cu") -> dict:
            return {
                "owner": "octocat",
                "repo": "proj",
                "clone_path": str(clone_dir),
                "file_count": 2,
                "files": [
                    {
                        "path": "a.cu",
                        "filename": "a.cu",
                        "size_bytes": 40,
                        "source": (clone_dir / "a.cu").read_text(),
                    },
                    {
                        "path": "b.cu",
                        "filename": "b.cu",
                        "size_bytes": 40,
                        "source": (clone_dir / "b.cu").read_text(),
                    },
                ],
            }

        kv: dict[str, int] = {}

        class FakeRedisConn:
            def ping(self) -> bool:
                return True

            def set(self, key: str, value: int, ex: int | None = None) -> None:
                kv[key] = int(value)

            def decr(self, key: str) -> int:
                kv[key] = kv.get(key, 0) - 1
                return kv[key]

            def decrby(self, key: str, amount: int) -> int:
                kv[key] = kv.get(key, 0) - amount
                return kv[key]

            def delete(self, key: str) -> int:
                return 1 if kv.pop(key, None) is not None else 0

        enqueued_calls: list[dict] = []

        class FakeQueue:
            def __init__(self, name: str, connection=None) -> None:
                self.name = name

            def enqueue(self, fn, **kwargs) -> None:
                enqueued_calls.append({"fn": fn, **kwargs})

        fake_redis_conn = FakeRedisConn()
        monkeypatch.setattr(repo_cloner, "fetch_repo_contents", fake_fetch)
        monkeypatch.setitem(
            sys.modules,
            "redis",
            SimpleNamespace(Redis=SimpleNamespace(from_url=lambda *a, **kw: fake_redis_conn)),
        )
        monkeypatch.setitem(sys.modules, "rq", SimpleNamespace(Queue=FakeQueue))

        resp = TestClient(app).post(
            "/api/translate-repo",
            json={"repo_url": "octocat/proj", "file_pattern": "**/*.cu"},
        )
        assert resp.status_code == 200
        assert not temp_parent.exists()  # original cloned repo cleaned up in finally
        assert len(enqueued_calls) == 2

        snap_dir = enqueued_calls[0]["snapshot_dir"]
        assert snap_dir and Path(snap_dir).is_dir()
        assert Path(snap_dir).parent == sandbox_work
        assert (Path(snap_dir) / "include" / "helper.cuh").is_file()
        assert not (Path(snap_dir) / "a.cu").exists()
        for call in enqueued_calls:
            assert call["include_dirs"] == [snap_dir]
            assert call["allowed_include_roots"] == [snap_dir]

        forwarded_calls: list[dict] = []

        async def fake_run_agent(**kwargs):
            forwarded_calls.append(kwargs)
            return TResult(
                job_id=kwargs["job_id"],
                status=JobStatus.DONE,
                cuda_source=kwargs["cuda_source"],
                translated_code="__global__ void ok() {}",
            )

        monkeypatch.setattr(task_mod, "run_agent", fake_run_agent)
        monkeypatch.setattr(
            task_mod,
            "get_job_store",
            lambda: SimpleNamespace(set=lambda jid, res: None),
        )

        # First worker finishes: snapshot_dir remains alive for the second worker
        task_mod.translate_task(
            job_id=enqueued_calls[0]["job_id"],
            cuda_source=enqueued_calls[0]["cuda_source"],
            filename=enqueued_calls[0]["filename"],
            include_dirs=enqueued_calls[0]["include_dirs"],
            allowed_include_roots=enqueued_calls[0]["allowed_include_roots"],
            snapshot_dir=enqueued_calls[0]["snapshot_dir"],
            batch_id=enqueued_calls[0]["batch_id"],
        )
        assert Path(snap_dir).exists()

        # Second (last) worker finishes: snapshot_dir is cleaned up
        task_mod.translate_task(
            job_id=enqueued_calls[1]["job_id"],
            cuda_source=enqueued_calls[1]["cuda_source"],
            filename=enqueued_calls[1]["filename"],
            include_dirs=enqueued_calls[1]["include_dirs"],
            allowed_include_roots=enqueued_calls[1]["allowed_include_roots"],
            snapshot_dir=enqueued_calls[1]["snapshot_dir"],
            batch_id=enqueued_calls[1]["batch_id"],
        )
        assert not Path(snap_dir).exists()
        assert len(forwarded_calls) == 2
        for fwd in forwarded_calls:
            assert fwd["include_dirs"] == [snap_dir]
            assert fwd["allowed_include_roots"] == [snap_dir]
