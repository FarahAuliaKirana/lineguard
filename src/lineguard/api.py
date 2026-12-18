"""FastAPI service over the events table."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import func, select, text
from sqlalchemy.engine import Engine

from lineguard.db import events, get_engine, init_db

Bucket = Literal["minute", "hour", "day"]

_MYSQL_FMT = {"minute": "%Y-%m-%d %H:%i:00", "hour": "%Y-%m-%d %H:00:00", "day": "%Y-%m-%d 00:00:00"}
_SQLITE_FMT = {"minute": "%Y-%m-%d %H:%M:00", "hour": "%Y-%m-%d %H:00:00", "day": "%Y-%m-%d 00:00:00"}


def _bucket_expr(engine: Engine, bucket: str):
    if engine.dialect.name == "mysql":
        return func.date_format(events.c.ts, _MYSQL_FMT[bucket])
    if engine.dialect.name == "sqlite":
        return func.strftime(_SQLITE_FMT[bucket], events.c.ts)
    raise HTTPException(500, f"unsupported database dialect {engine.dialect.name}")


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
        b = _bucket_expr(engine, bucket).label("bucket")
        q = (
            select(b, events.c.camera_id, events.c.line_or_zone, events.c.event_type, func.count().label("n"))
            .where(events.c.event_type.in_(["cross_in", "cross_out"]))
            .group_by(b, events.c.camera_id, events.c.line_or_zone, events.c.event_type)
            .order_by(b)
        )
        if camera:
            q = q.where(events.c.camera_id == camera)
        if line:
            q = q.where(events.c.line_or_zone == line)
        if from_:
            q = q.where(events.c.ts >= from_)
        if to:
            q = q.where(events.c.ts < to)
        rows: dict[tuple, dict] = {}
        with engine.connect() as conn:
            for r in conn.execute(q):
                key = (str(r.bucket), r.camera_id, r.line_or_zone)
                row = rows.setdefault(key, {"bucket": key[0], "camera_id": key[1], "line": key[2], "in": 0, "out": 0})
                row["in" if r.event_type == "cross_in" else "out"] = int(r.n)
        return {"bucket": bucket, "counts": list(rows.values())}

    @app.get("/events")
    def list_events(
        limit: int = Query(100, ge=1, le=1000),
        camera: str | None = None,
        event_type: str | None = None,
    ) -> dict:
        q = select(events).order_by(events.c.ts.desc(), events.c.id.desc()).limit(limit)
        if camera:
            q = q.where(events.c.camera_id == camera)
        if event_type:
            q = q.where(events.c.event_type == event_type)
        with engine.connect() as conn:
            items = [dict(r._mapping) for r in conn.execute(q)]
        for it in items:
            it["ts"] = it["ts"].isoformat()
        return {"events": items}

    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn lineguard.api:app_factory --factory`."""
    return create_app()
