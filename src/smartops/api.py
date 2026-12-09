"""FastAPI backend: the copilot API, the React UI and the SOP PDFs (so citations open the right page)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .graph import Copilot

STATIC = Path(__file__).parent / "static"


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def create_app(copilot: Copilot | None = None) -> FastAPI:
    settings = copilot.settings if copilot else Settings()
    app = FastAPI(title="SmartOps", version="0.1.0")
    state: dict = {"copilot": copilot}

    def get() -> Copilot:
        if state["copilot"] is None:  # built on first use so the server starts fast
            state["copilot"] = Copilot(settings)
        return state["copilot"]

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model": settings.model, "retrieval": settings.retrieval}

    @app.post("/api/ask")
    def ask(q: Question) -> dict:  # sync: FastAPI runs it in a worker thread
        try:
            return get().ask(q.question)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"copilot failed: {e}") from e

    app.mount("/sops", StaticFiles(directory=settings.sops_dir), name="sops")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
