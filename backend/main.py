"""PhishGuard API. Serves the built React app from frontend/dist when present."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import analytics, prediction
from backend.services.prediction_service import get_service

DIST = Path(os.getenv("PHISHGUARD_FRONTEND", "frontend/dist"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_service()          # load models once at startup
    yield


app = FastAPI(title="PhishGuard API", version="1.0.0",
              description="Explainable ML detection of malicious / phishing URLs (Char-CNN + LightGBM/SHAP).",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_methods=["*"], allow_headers=["*"])
app.include_router(prediction.router)
app.include_router(analytics.router)

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
