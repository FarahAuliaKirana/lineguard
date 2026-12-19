"""Read-only queries over the events table, shared by the REST API and the Ask LineGuard agent.

Every function takes plain, validated parameters and builds a parameterised
SQLAlchemy query, so neither an HTTP client nor an LLM can run arbitrary SQL.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from lineguard.db import events

Bucket = Literal["minute", "hour", "day"]
BUCKETS = ("minute", "hour", "day")
CROSSINGS = ("cross_in", "cross_out")
ZONE_EVENTS = ("zone_enter", "zone_exit", "zone_alarm")
EVENT_TYPES = CROSSINGS + ZONE_EVENTS
ORDERS = ("newest", "oldest")

_MYSQL_FMT = {"minute": "%Y-%m-%d %H:%i:00", "hour": "%Y-%m-%d %H:00:00", "day": "%Y-%m-%d 00:00:00"}
_SQLITE_FMT = {"minute": "%Y-%m-%d %H:%M:00", "hour": "%Y-%m-%d %H:00:00", "day": "%Y-%m-%d 00:00:00"}


class QueryError(ValueError):
    """Invalid parameters (unknown bucket, end before start, ...)."""


def bucket_expr(engine: Engine, bucket: str):
    if bucket not in BUCKETS:
        raise QueryError(f"bucket must be one of {BUCKETS}, got {bucket!r}")
    if engine.dialect.name == "mysql":
        return func.date_format(events.c.ts, _MYSQL_FMT[bucket])
    if engine.dialect.name == "sqlite":
        return func.strftime(_SQLITE_FMT[bucket], events.c.ts)
    raise QueryError(f"unsupported database dialect {engine.dialect.name}")


def _filters(q, camera=None, name=None, start=None, end=None):
    if start and end and end <= start:
        raise QueryError(f"end ({end}) must be after start ({start})")
    if camera:
        q = q.where(events.c.camera_id == camera)
    if name:
        q = q.where(events.c.line_or_zone == name)
    if start:
        q = q.where(events.c.ts >= start)
    if end:
        q = q.where(events.c.ts < end)
    return q


def _iso(v) -> str | None:
    return v.isoformat(sep=" ") if isinstance(v, datetime) else (str(v) if v is not None else None)


def list_cameras(engine: Engine) -> list[dict]:
    """Cameras with their lines, zones and the time range covered by the data."""
    q = select(
        events.c.camera_id,
        events.c.line_or_zone,
        events.c.event_type,
        func.min(events.c.ts).label("first"),
        func.max(events.c.ts).label("last"),
    ).group_by(events.c.camera_id, events.c.line_or_zone, events.c.event_type)
    cams: dict[str, dict] = {}
    with engine.connect() as conn:
        for r in conn.execute(q):
            c = cams.setdefault(r.camera_id, {"camera_id": r.camera_id, "lines": set(), "zones": set(), "ts": []})
            (c["lines"] if r.event_type in CROSSINGS else c["zones"]).add(r.line_or_zone)
            c["ts"] += [r.first, r.last]
    out = []
    for c in sorted(cams.values(), key=lambda c: c["camera_id"]):
        ts = [t if isinstance(t, datetime) else datetime.fromisoformat(str(t)) for t in c["ts"]]
        out.append(
            {
                "camera_id": c["camera_id"],
                "lines": sorted(c["lines"]),
                "zones": sorted(c["zones"]),
                "first_event": _iso(min(ts)),
                "last_event": _iso(max(ts)),
            }
        )
    return out


def count_crossings(
    engine: Engine,
    camera: str | None = None,
    line: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict:
    """Total `in` / `out` crossings in [start, end)."""
    q = _filters(
        select(events.c.event_type, func.count().label("n")).where(events.c.event_type.in_(CROSSINGS)),
        camera,
        line,
        start,
        end,
    ).group_by(events.c.event_type)
    n = {"cross_in": 0, "cross_out": 0}
    with engine.connect() as conn:
        for r in conn.execute(q):
            n[r.event_type] = int(r.n)
    return {"in": n["cross_in"], "out": n["cross_out"], "total": n["cross_in"] + n["cross_out"]}


def crossings_timeseries(
    engine: Engine,
    camera: str | None = None,
    line: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    bucket: str = "hour",
) -> list[dict]:
    """`in` / `out` per time bucket, camera and line, oldest first."""
    b = bucket_expr(engine, bucket).label("bucket")
    q = (
        _filters(
            select(b, events.c.camera_id, events.c.line_or_zone, events.c.event_type, func.count().label("n")).where(
                events.c.event_type.in_(CROSSINGS)
            ),
            camera,
            line,
            start,
            end,
        )
        .group_by(b, events.c.camera_id, events.c.line_or_zone, events.c.event_type)
        .order_by(b)
    )
    rows: dict[tuple, dict] = {}
    with engine.connect() as conn:
        for r in conn.execute(q):
            key = (str(r.bucket), r.camera_id, r.line_or_zone)
            row = rows.setdefault(key, {"bucket": key[0], "camera_id": key[1], "line": key[2], "in": 0, "out": 0})
            row["in" if r.event_type == "cross_in" else "out"] = int(r.n)
    return list(rows.values())


def zone_stats(
    engine: Engine,
    camera: str | None = None,
    zone: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[dict]:
    """Per camera and zone: entries, exits, dwell alarms and dwell time of completed visits."""
    q = _filters(
        select(
            events.c.camera_id,
            events.c.line_or_zone,
            events.c.event_type,
            func.count().label("n"),
            func.avg(events.c.dwell_seconds).label("avg_dwell"),
            func.max(events.c.dwell_seconds).label("max_dwell"),
        ).where(events.c.event_type.in_(ZONE_EVENTS)),
        camera,
        zone,
        start,
        end,
    ).group_by(events.c.camera_id, events.c.line_or_zone, events.c.event_type)
    out: dict[tuple, dict] = {}
    with engine.connect() as conn:
        for r in conn.execute(q):
            s = out.setdefault(
                (r.camera_id, r.line_or_zone),
                {
                    "camera_id": r.camera_id,
                    "zone": r.line_or_zone,
                    "enters": 0,
                    "exits": 0,
                    "alarms": 0,
                    "avg_dwell_s": None,
                    "max_dwell_s": None,
                },
            )
            s[{"zone_enter": "enters", "zone_exit": "exits", "zone_alarm": "alarms"}[r.event_type]] = int(r.n)
            if r.event_type == "zone_exit" and r.avg_dwell is not None:
                s["avg_dwell_s"] = round(float(r.avg_dwell), 1)
                s["max_dwell_s"] = round(float(r.max_dwell), 1)
    return [out[k] for k in sorted(out)]


def recent_events(
    engine: Engine,
    limit: int = 100,
    camera: str | None = None,
    event_type: str | None = None,
    name: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    order: str = "newest",
) -> list[dict]:
    """Events newest first, or oldest first with ``order="oldest"`` (e.g. the first arrival of a day)."""
    if not 1 <= limit <= 1000:
        raise QueryError("limit must be between 1 and 1000")
    if event_type and event_type not in EVENT_TYPES:
        raise QueryError(f"event_type must be one of {EVENT_TYPES}, got {event_type!r}")
    if order not in ORDERS:
        raise QueryError(f"order must be one of {ORDERS}, got {order!r}")
    q = _filters(select(events), camera, name, start, end)
    if event_type:
        q = q.where(events.c.event_type == event_type)
    if order == "oldest":
        q = q.order_by(events.c.ts.asc(), events.c.id.asc())
    else:
        q = q.order_by(events.c.ts.desc(), events.c.id.desc())
    q = q.limit(limit)
    with engine.connect() as conn:
        items = [dict(r._mapping) for r in conn.execute(q)]
    for it in items:
        it["ts"] = _iso(it["ts"])
    return items
