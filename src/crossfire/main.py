"""
FastAPI application entry point.
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from crossfire import __version__
from crossfire.config import settings
from crossfire.middleware.basic_auth import BasicAuthMiddleware
from crossfire.middleware.rate_limit import RateLimitMiddleware
from crossfire.middleware.size_limit import RequestSizeLimitMiddleware
from crossfire.routers import jobs, memory, stream, translate
from crossfire.ws.handler import router as ws_router
from crossfire.ws.handler import start_ws_pubsub, stop_ws_pubsub

# ============================================================
# Lifespan — startup and shutdown hooks
# ============================================================

# Module-global so /health can report real uptime
_STARTUP_TIME: float = 0.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler with graceful shutdown."""
    global _STARTUP_TIME
    logger.info(f"Starting {settings.app_name} v{__version__}")
    startup_time = time.time()
    _STARTUP_TIME = startup_time

    logger.info(f"  AMD GPU enabled: {settings.amd_gpu_enabled}")
    logger.info(f"  vLLM URL: {settings.vllm_url}")
    logger.info(f"  Fireworks configured: {bool(settings.fireworks_api_key)}")
    logger.info(f"  ChromaDB: {settings.chroma_host or 'local file mode'}")
    logger.info(f"  Sandbox: {settings.sandbox_container}")

    # Check sandbox availability (non-blocking)
    try:
        from crossfire.sandbox.compiler import SandboxClient
        client = SandboxClient()
        if client.is_available():
            logger.info("  Sandbox: AVAILABLE (Docker mode)")
        elif client.is_direct_mode():
            logger.info("  Sandbox: AVAILABLE (Direct hipcc mode)")
        else:
            logger.warning("  Sandbox: NOT AVAILABLE")
    except (ImportError, OSError, RuntimeError) as e:
        logger.warning(f"  Sandbox check failed: {e}")

    # Check vLLM availability
    try:
        import httpx
    except ImportError as e:
        logger.warning(f"  vLLM check skipped: {e}")
    else:
        try:
            async with httpx.AsyncClient() as http:
                resp = await http.get(f"{settings.vllm_url}/health", timeout=2.0)
                if resp.status_code == 200:
                    logger.info("  vLLM: AVAILABLE")
                else:
                    logger.warning(f"  vLLM: status {resp.status_code}")
        except (httpx.HTTPError, OSError, ValueError) as e:
            logger.warning(f"  vLLM not reachable: {e}")

    # Check HIPIFY availability
    import shutil
    if shutil.which("hipify-clang") or shutil.which("hipify-perl"):
        logger.info("  HIPIFY: AVAILABLE")
    else:
        logger.info("  HIPIFY: not on PATH (will use LLM-only mode)")

    logger.info(f"Startup complete in {time.time() - startup_time:.2f}s")

    await start_ws_pubsub()

    yield

    # ---- Graceful Shutdown ----
    logger.info("Shutting down gracefully...")
    await stop_ws_pubsub()
    try:
        from crossfire.agents.routing import ModelRouter
        router = ModelRouter()
        await router.close()
    except (ImportError, OSError, RuntimeError) as e:
        logger.warning(f"Error closing model clients: {e}")

    try:
        from crossfire.jobs.store import get_job_store
        store = get_job_store()
        await store.aclose()
    except (ImportError, OSError, RuntimeError) as e:
        logger.debug(f"JobStore shutdown skipped: {e}")

    logger.info("Shutdown complete.")


# ============================================================
# App
# ============================================================

app = FastAPI(
    title=settings.app_name,
    description="""
**Crossfire** — Autonomous CUDA-to-ROCm Translation Agent

Takes a CUDA codebase, produces a validated, compiled, and benchmarked ROCm
equivalent running on AMD MI300X GPUs.
    """,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ---- Middleware (Starlette add_middleware is LIFO: last added runs outermost) ----
# Execution order on request:
#   CORSMiddleware -> GZipMiddleware -> RateLimitMiddleware -> BasicAuthMiddleware -> RequestSizeLimitMiddleware -> Router
app.add_middleware(RequestSizeLimitMiddleware, max_body_bytes=1_048_576)
app.add_middleware(BasicAuthMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_minute=60, burst=100)
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# ============================================================
# Routes
# ============================================================

@app.get("/", tags=["meta"])
async def root():
    """Root endpoint — basic info."""
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "ui": "/ui",
    }


@app.get("/health", tags=["meta"], response_model=None)
async def health():
    """Health check — used by Docker and load balancers. Async throughout."""
    import shutil
    import subprocess

    import httpx

    from crossfire.schemas import HealthResponse

    amd_available = False
    vllm_available = False
    sandbox_available = False
    hipify_available = False

    # Check AMD GPU (async via to_thread)
    async def _check_amd():
        try:
            result = await asyncio.to_thread(
                subprocess.run, ["rocm-smi", "--showproductname"],
                check=False, capture_output=True, text=True, timeout=2,
            )
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    # Check sandbox (async via to_thread)
    async def _check_sandbox():
        try:
            result = await asyncio.to_thread(
                subprocess.run,
                ["docker", "ps", "--filter", f"name={settings.sandbox_container}", "-q"],
                check=False, capture_output=True, text=True, timeout=2,
            )
            return bool(result.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            return False

    amd_available = await _check_amd()
    sandbox_available = await _check_sandbox()

    # Direct-mode sandbox (hipcc on PATH) also counts as available
    if not sandbox_available and shutil.which("hipcc"):
        sandbox_available = True

    # Check vLLM (already async)
    try:
        async with httpx.AsyncClient() as http:
            resp = await http.get(f"{settings.vllm_url}/health", timeout=2.0)
            vllm_available = resp.status_code == 200
    except (httpx.HTTPError, OSError) as e:
        logger.debug(f"vLLM health probe failed: {e}")

    # Check HIPIFY
    hipify_available = bool(shutil.which("hipify-clang") or shutil.which("hipify-perl"))

    # Real uptime from module-global set in lifespan
    uptime = time.time() - _STARTUP_TIME if _STARTUP_TIME else 0.0

    return HealthResponse(
        status="ok",
        version=__version__,
        amd_gpu_available=amd_available,
        vllm_available=vllm_available,
        fireworks_configured=bool(settings.fireworks_api_key),
        chroma_available=settings.chroma_available,
        sandbox_available=sandbox_available,
        hipify_available=hipify_available,
        uptime_seconds=uptime,
    )


# ---- Routers ----
app.include_router(translate.router, prefix="/api", tags=["translation"])
app.include_router(jobs.router, prefix="/api", tags=["jobs"])
app.include_router(memory.router, prefix="/api", tags=["memory"])
app.include_router(stream.router, prefix="/api", tags=["streaming"])
app.include_router(ws_router, tags=["websocket"])


# ============================================================
# Standalone UI (served from src/crossfire/ui/index.html)
# ============================================================

@app.get("/ui", tags=["ui"])
async def ui_redirect():
    """Redirect /ui to /ui/ for the static UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui/")


@app.get("/ui/", tags=["ui"])
async def ui_index():
    """Serve the standalone Crossfire UI (no Node.js build required).

    Includes cache-busting headers so browsers always fetch the latest version.
    """
    from importlib import resources
    from pathlib import Path

    from fastapi.responses import HTMLResponse

    html_content: str | None = None
    try:
        pkg_ui = resources.files("crossfire").joinpath("ui", "index.html")
        if pkg_ui.is_file():
            html_content = pkg_ui.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, TypeError, OSError):
        pass

    if html_content is None:
        ui_path = Path(__file__).parent / "ui" / "index.html"
        if ui_path.exists():
            html_content = ui_path.read_text(encoding="utf-8")

    if html_content is not None:
        return HTMLResponse(
            html_content,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return HTMLResponse("<h1>UI not found</h1>", status_code=404)


# ============================================================
# Exception handlers
# ============================================================


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Catch-all for unhandled exceptions without leaking internal details."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "crossfire.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level="info" if settings.debug else "warning",
    )
