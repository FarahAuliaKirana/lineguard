"""A deterministic, clearly synthetic week of events for three cameras.

The MOT17 clips are 20-35 seconds long, which is not enough to ask "what was the
busiest hour yesterday?". This generator produces a week of plausible site traffic
(shift starts and ends, a lunch peak, a restricted forklift area) so the Ask
LineGuard agent can be evaluated on questions with known answers. It is used for
the agent evaluation only, never for the vision results.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import insert
from sqlalchemy.engine import Engine

from lineguard.db import events, init_db

START = datetime(2026, 12, 7)  # Monday
NOW = datetime(2026, 12, 14, 10, 0)  # the following Monday, 10:00: reference time of the evaluation
FPS = 25

# hour -> expected people per hour on a weekday
GATE_IN = {6: 15, 7: 110, 8: 55, 9: 15, 10: 8, 11: 6, 12: 10, 13: 12, 14: 6, 15: 5, 16: 8, 17: 6, 18: 4}
GATE_OUT = {7: 4, 8: 5, 9: 6, 10: 6, 11: 8, 12: 12, 13: 9, 14: 6, 15: 12, 16: 95, 17: 50, 18: 12, 19: 5}
CANTEEN_IN = {7: 3, 8: 3, 9: 5, 10: 6, 11: 40, 12: 70, 13: 15, 14: 5, 15: 4}
CANTEEN_OUT = {7: 2, 8: 3, 9: 5, 10: 6, 11: 10, 12: 60, 13: 50, 14: 8, 15: 5}
DOCK = {h: 4 for h in range(6, 19)}
FORKLIFT = {h: 1.5 for h in range(7, 18)}

CAMERAS = {
    "demo-gate": {"lines": ["main_gate"], "zones": []},
    "demo-canteen": {"lines": ["door"], "zones": ["queue"]},
    "demo-warehouse": {"lines": ["dock_door"], "zones": ["forklift_area"]},
}
ALARM_AFTER = {"queue": 300.0, "forklift_area": 30.0}


def _scale(day: datetime, camera: str) -> float:
    if day.weekday() == 5:  # Saturday: reduced shift, warehouse half staffed
        return 0.5 if camera == "demo-warehouse" else 0.25
    if day.weekday() == 6:
        return 0.15
    return 1.0


def generate(seed: int = 7, start: datetime = START, now: datetime = NOW) -> list[dict]:
    """All events between `start` and `now`, sorted by time."""
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    track = [0]

    def ev(camera, ts, etype, name, dwell=None, tid=None):
        if tid is None:
            track[0] += 1
            tid = track[0]
        out.append(
            {
                "camera_id": camera,
                "ts": ts.replace(microsecond=0),
                "frame": int((ts - start).total_seconds() * FPS),
                "track_id": tid,
                "cls": "person",
                "event_type": etype,
                "line_or_zone": name,
                "confidence": round(float(rng.uniform(0.45, 0.95)), 3),
                "dwell_seconds": dwell,
            }
        )
        return tid

    def times(day, hour, rate):
        n = rng.poisson(rate)
        secs = np.sort(rng.integers(0, 3600, n))
        return [day + timedelta(hours=hour, seconds=int(s)) for s in secs]

    def crossings(camera, line, day, table, etype, factor):
        for hour, rate in table.items():
            for ts in times(day, hour, rate * factor):
                ev(camera, ts, etype, line)

    def visits(camera, zone, day, table, factor, dwell_fn):
        for hour, rate in table.items():
            for ts in times(day, hour, rate * factor):
                dwell = round(float(dwell_fn()), 1)
                tid = ev(camera, ts, "zone_enter", zone)
                if dwell > ALARM_AFTER[zone]:
                    ev(camera, ts + timedelta(seconds=ALARM_AFTER[zone]), "zone_alarm", zone, dwell=None, tid=tid)
                ev(camera, ts + timedelta(seconds=dwell), "zone_exit", zone, dwell=dwell, tid=tid)

    day = start
    while day < now:
        f = {c: _scale(day, c) for c in CAMERAS}
        gate_out = dict(GATE_OUT)
        if day == datetime(2026, 12, 10):  # Thursday: early release, the evening peak moves to 15:00
            gate_out[15] = 170
            gate_out[16] = 20
        crossings("demo-gate", "main_gate", day, GATE_IN, "cross_in", f["demo-gate"])
        crossings("demo-gate", "main_gate", day, gate_out, "cross_out", f["demo-gate"])
        crossings("demo-canteen", "door", day, CANTEEN_IN, "cross_in", f["demo-canteen"])
        crossings("demo-canteen", "door", day, CANTEEN_OUT, "cross_out", f["demo-canteen"])
        visits(
            "demo-canteen",
            "queue",
            day,
            {h: r * 0.8 for h, r in CANTEEN_IN.items()},
            f["demo-canteen"],
            lambda: 20 + rng.lognormal(np.log(150), 0.5),
        )
        crossings("demo-warehouse", "dock_door", day, DOCK, "cross_in", f["demo-warehouse"])
        crossings("demo-warehouse", "dock_door", day, DOCK, "cross_out", f["demo-warehouse"])
        visits(
            "demo-warehouse",
            "forklift_area",
            day,
            FORKLIFT,
            f["demo-warehouse"],
            lambda: 3 + rng.exponential(25),
        )
        day += timedelta(days=1)
    out = [e for e in out if e["ts"] < now]
    out.sort(key=lambda e: (e["ts"], e["camera_id"], e["track_id"]))
    return out


def seed(engine: Engine, rows: list[dict] | None = None, replace: bool = True) -> int:
    """Write the synthetic events (only `demo-*` cameras are deleted when replacing)."""
    rows = rows if rows is not None else generate()
    init_db(engine)
    with engine.begin() as conn:
        if replace:
            conn.execute(events.delete().where(events.c.camera_id.like("demo-%")))
        for i in range(0, len(rows), 2000):
            conn.execute(insert(events), rows[i : i + 2000])
    return len(rows)
