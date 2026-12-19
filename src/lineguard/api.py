"""FastAPI service over the events table."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.engine import Engine

from lineguard import queries
from lineguard.db import get_engine, init_db
from lineguard.queries import Bucket, QueryError


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    now: datetime | None = Field(None, description="reference time for 'today', 'yesterday', ...; default: now")


def create_app(engine: Engine | None = None) -> FastAPI:
    engine = engine or get_engine()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        init_db(engine)
        yield

    app = FastAPI(title="LineGuard API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return {"status": "ok", "database": "ok"}
        except Exception as exc:  # report, do not crash the probe
            raise HTTPException(503, f"database unavailable: {type(exc).__name__}") from exc

    @app.get("/counts")
    def counts(
        camera: str | None = None,
        from_: datetime | None = Query(None, alias="from"),
        to: datetime | None = None,
        bucket: Bucket = "hour",
        line: str | None = None,
    ) -> dict:
        try:
            rows = queries.crossings_timeseries(engine, camera, line, from_, to, bucket)
        except QueryError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"bucket": bucket, "counts": rows}

    @app.get("/events")
    def list_events(
        limit: int = Query(100, ge=1, le=1000),
        camera: str | None = None,
        event_type: str | None = None,
        order: str = "newest",
    ) -> dict:
        try:
            return {"events": queries.recent_events(engine, limit, camera, event_type, order=order)}
        except QueryError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/cameras")
    def cameras() -> dict:
        return {"cameras": queries.list_cameras(engine)}

    @app.get("/zones")
    def zones(
        camera: str | None = None,
        zone: str | None = None,
        from_: datetime | None = Query(None, alias="from"),
        to: datetime | None = None,
    ) -> dict:
        try:
            return {"zones": queries.zone_stats(engine, camera, zone, from_, to)}
        except QueryError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        from lineguard.agent import Agent
        from lineguard.llm import LLMConfigError, model_from_env

        try:
            model = model_from_env()
        except LLMConfigError as exc:
            raise HTTPException(503, f"Ask LineGuard is not configured: {exc}") from exc
        return Agent(engine, model).ask(req.question, now=req.now).to_dict()

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn lineguard.api:app_factory --factory`."""
    return create_app()
