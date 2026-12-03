"""
Main FastAPI Application Entrypoint (`app/main.py`).
Initializes SQLite persistence, ensures benchmark sample gallery exists,
mounts static sample images, and exposes `/api/v1` endpoints.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import BENCHMARK_CSV_PATH, router, run_all_benchmark_samples
from app.core.database import fetch_history_with_metrics, init_database


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
SCRIPTS_PIPELINE_DIR = PROJECT_ROOT / "scripts" / "data_pipeline"


def ensure_sample_gallery_ready() -> None:
    """Automatically generate synthetic benchmark samples if not present on disk."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    if not BENCHMARK_CSV_PATH.exists():
        if str(SCRIPTS_PIPELINE_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_PIPELINE_DIR))
        from prepare_benchmark import prepare_all_benchmarks  # type: ignore

        prepare_all_benchmarks()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    init_database()
    ensure_sample_gallery_ready()
    # Pre-populate initial benchmark runs if database is empty so History & Metrics work out-of-the-box
    current_history = fetch_history_with_metrics(limit=5)
    if current_history.summary.total_inspections == 0:
        run_all_benchmark_samples(force_monocular_depth=False)
    yield


app = FastAPI(
    title="AI 3D Gate Truck Inspection System API",
    description=(
        "Automated 2D-to-3D Computer Vision & Volumetric Metrology Pipeline "
        "for Factory Gate Material Transport Truck Inspection."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_SAMPLES_DIR = SAMPLES_DIR / "videos"
VIDEO_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATED_VIDEOS_DIR = PROJECT_ROOT / "backend" / "static" / "annotated_videos"
ANNOTATED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADED_VIDEOS_DIR = PROJECT_ROOT / "backend" / "static" / "uploaded_videos"
UPLOADED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
app.mount("/static/videos", StaticFiles(directory=str(VIDEO_SAMPLES_DIR)), name="videos")
app.mount("/static/annotated_videos", StaticFiles(directory=str(ANNOTATED_VIDEOS_DIR)), name="annotated_videos")
app.mount("/static/uploaded_videos", StaticFiles(directory=str(UPLOADED_VIDEOS_DIR)), name="uploaded_videos")

app.include_router(router)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "service": "ai-3d-gate-truck-inspection-backend"}
