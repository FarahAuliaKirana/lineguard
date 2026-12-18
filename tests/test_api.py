from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from lineguard.api import create_app
from lineguard.counter import Event
from lineguard.sinks import EventClock, SQLSink


@pytest.fixture()
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    clock = EventClock(fps=1.0, start=datetime(2026, 1, 1, 8, 0, 0))
    sink = SQLSink(engine, "cam-a", clock, batch_size=2)
    sink.write(
        [
            Event(10, 1, "cross_in", "door"),  # 08:00:10
            Event(20, 2, "cross_in", "door"),  # 08:00:20
            Event(30, 2, "cross_out", "door"),  # 08:00:30
            Event(3700, 3, "cross_in", "door"),  # 09:01:40
            Event(3710, 3, "zone_enter", "machine"),  # not a crossing
        ]
    )
    sink.close()
    other = SQLSink(engine, "cam-b", clock)
    other.write([Event(5, 9, "cross_in", "gate")])
    other.close()
    with TestClient(create_app(engine)) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}


def test_counts_by_hour(client):
    body = client.get("/counts", params={"camera": "cam-a", "bucket": "hour"}).json()
    assert body["counts"] == [
        {"bucket": "2026-01-01 08:00:00", "camera_id": "cam-a", "line": "door", "in": 2, "out": 1},
        {"bucket": "2026-01-01 09:00:00", "camera_id": "cam-a", "line": "door", "in": 1, "out": 0},
    ]


def test_counts_time_filter(client):
    body = client.get(
        "/counts", params={"camera": "cam-a", "from": "2026-01-01T09:00:00", "to": "2026-01-01T10:00:00"}
    ).json()
    assert [(r["in"], r["out"]) for r in body["counts"]] == [(1, 0)]


def test_events_latest_first_with_limit(client):
    body = client.get("/events", params={"limit": 2, "camera": "cam-a"}).json()
    assert [e["event_type"] for e in body["events"]] == ["zone_enter", "cross_in"]
    assert body["events"][0]["line_or_zone"] == "machine"


def test_events_limit_validation(client):
    assert client.get("/events", params={"limit": 0}).status_code == 422
