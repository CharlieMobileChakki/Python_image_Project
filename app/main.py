"""Main FastAPI application for Arangtik Garment AI.

Provides:
- Browser Studio UI (served at / and /ui).
- Production APIs:
  - POST /api/generate-cloth (ChatGPT Vision + Seedream -> 2048x2048 studio PNG)
  - POST /api/generate-jewelry (Jewelry Studio -> one 2048x2048 white-background PNG per product)
  - POST /api/virtual-tryon (ChatGPT Vision and Seedream)
  - POST /api/qwen-image (Legacy path for direct garment PNG generation)
  - POST /api/forward-downstream (Forward generated PNGs to external API)
  - GET /api/outputs/{filename} (Direct studio PNG retrieval)
"""
from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.core.avatar.routes import avatar_router
from app.core.studio.direct_cloth import reconstruction_router
from app.core.studio.routes import router as api_router
from app.core.test_lab.routes import test_lab_router
from app.core.tryon.routes import virtual_tryon_router
from app.core.tryon.pose_catalog import pose_catalog_router
from app.integrations.flux1.client import FLUX1_MODEL_LABEL, FLUX1_PARALLEL_JOBS, is_flux1_configured
from app.integrations.mongodb import database_connection
from app.integrations.prompt_store import capture_request_prompts, prepare_prompt_collections
from app.config import OUTPUT_DIR
from app.schemas import HealthResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUTS_DIR = OUTPUT_DIR
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _configure_app_logging() -> None:
    """Ensure app.* INFO/WARNING logs emit to stderr under Uvicorn without duplicate propagation."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        app_logger.addHandler(handler)


_configure_app_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup banner for lightweight API orchestrator (delegates inference to remote GPU)."""
    async with database_connection() as database:
        app.state.db = database
        await prepare_prompt_collections(database)
        print("Arangtik Garment AI ready (ChatGPT Vision + Seedream via Flux1.ai).")
        try:
            yield
        finally:
            app.state.db = None


app = FastAPI(
    title="Arangtik Garment AI",
    version="4.1.0",
    description="AI Studio Generator via ChatGPT Vision and Seedream 5.0 Flash.",
    lifespan=lifespan,
    dependencies=[Depends(capture_request_prompts)],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Garment-Category",
        "X-Garment-Label",
        "X-Execution-Time-Ms",
        "X-Model-Name",
    ],
)

app.include_router(api_router, prefix="/api")
app.include_router(reconstruction_router, prefix="/api")
app.include_router(virtual_tryon_router, prefix="/api")
app.include_router(pose_catalog_router, prefix="/api")
app.include_router(avatar_router, prefix="/api")
app.include_router(test_lab_router, prefix="/api")

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root_api(request: Request, response: Response):
    """Open Studio for browser navigation and provide discovery JSON for API clients."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept and "application/json" not in accept:
        return FileResponse(STATIC_DIR / "index.html", headers={"Vary": "Accept"})
    response.headers["Vary"] = "Accept"
    return {"service": "arangtik-garment-ai", "docs": "/docs", "health": "/health"}


@app.get("/ui", response_class=HTMLResponse)
async def ui_redirect():
    """Direct shortcut to Studio Web UI."""
    index_html = STATIC_DIR / "index.html"
    if index_html.exists():
        return HTMLResponse(content=index_html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Arangtik Garment AI</h1><p>UI file not found.</p>")


@app.get("/test-lab", response_class=HTMLResponse)
async def test_lab_ui():
    """Developer-only Automated Production Testing & Visual Debugging Dashboard."""
    lab_html = STATIC_DIR / "test_lab.html"
    if lab_html.exists():
        return HTMLResponse(content=lab_html.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Test Lab UI not found</h1><p>Expected app/static/test_lab.html</p>")


@app.get("/health", response_model=HealthResponse)
@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Report whether the app has credentials for hosted image generation."""
    openai_ready = bool(os.getenv("OPENAI_API_KEY", "").strip())
    flux1_ready = is_flux1_configured()
    batch_concurrency = FLUX1_PARALLEL_JOBS if flux1_ready else 1

    return HealthResponse(
        status="ok",
        service="arangtik-garment-ai",
        flow="Studio Pipeline (ChatGPT Vision + Seedream via Flux1.ai)",
        version="4.1.0",
        model=FLUX1_MODEL_LABEL,
        docs_url="/docs",
        ui_url="/ui",
        models_loaded={
            "openai_vision_configured": openai_ready,
            "qwen_gpu_worker_online": False,
            "flux1_configured": flux1_ready,
        },
        hardware={
            "cpu_cores": os.cpu_count() or 1,
            "device": "hosted",
            "backend": "flux1",
            "gpu_worker_url": "",
            "cuda_available": False,
            "gpu_name": "Flux1.ai",
            "vram_gb": 0.0,
            "workers_live": 0,
            "workers_total": 0,
            "batch_concurrency": batch_concurrency,
            "runpod_health": None,
        },
    )
