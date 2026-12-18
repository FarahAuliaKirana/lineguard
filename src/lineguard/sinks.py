"""Event sinks: batched SQL (MySQL), CSV, and the annotated video writer."""

from __future__ import annotations

import csv
import time
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.engine import Engine

from lineguard.counter import Event
from lineguard.db import events as events_table
from lineguard.db import init_db


class EventClock:
    """Maps frame numbers to timestamps: start_time + frame / fps."""

    def __init__(self, fps: float, start: datetime | None = None) -> None:
        self.fps = fps
        self.start = start or datetime.now().replace(microsecond=0)

    def ts(self, frame: int) -> datetime:
        return self.start + timedelta(seconds=frame / self.fps)


class SQLSink:
    """Buffers events and inserts them in batches (never one INSERT per frame)."""

    def __init__(
        self,
        engine: Engine,
        camera_id: str,
        clock: EventClock,
        batch_size: int = 200,
        flush_interval_s: float = 2.0,
    ) -> None:
        self.engine = engine
        self.camera_id = camera_id
        self.clock = clock
        self.batch_size = batch_size
        self.flush_interval_s = flush_interval_s
        self._buf: list[dict] = []
        self._last_flush = time.monotonic()
        self.written = 0
        init_db(engine)

    def write(self, events: Sequence[Event]) -> None:
        for e in events:
            self._buf.append(
                dict(
                    camera_id=self.camera_id,
                    ts=self.clock.ts(e.frame),
                    frame=e.frame,
                    track_id=e.track_id,
                    cls=e.cls,
                    event_type=e.event_type,
                    line_or_zone=e.name,
                    confidence=e.confidence,
                    dwell_seconds=e.dwell_seconds,
                )
            )
        if len(self._buf) >= self.batch_size or (
            self._buf and time.monotonic() - self._last_flush > self.flush_interval_s
        ):
            self.flush()

    def flush(self) -> None:
        if self._buf:
            with self.engine.begin() as conn:
                conn.execute(events_table.insert(), self._buf)
            self.written += len(self._buf)
            self._buf = []
        self._last_flush = time.monotonic()

    def close(self) -> None:
        self.flush()


class CSVSink:
    FIELDS = [
        "camera_id",
        "ts",
        "frame",
        "track_id",
        "cls",
        "event_type",
        "line_or_zone",
        "confidence",
        "dwell_seconds",
    ]

    def __init__(self, path: str | Path, camera_id: str, clock: EventClock) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        self._w.writeheader()
        self.camera_id = camera_id
        self.clock = clock

    def write(self, events: Sequence[Event]) -> None:
        for e in events:
            self._w.writerow(
                dict(
                    camera_id=self.camera_id,
                    ts=self.clock.ts(e.frame).isoformat(),
                    frame=e.frame,
                    track_id=e.track_id,
                    cls=e.cls,
                    event_type=e.event_type,
                    line_or_zone=e.name,
                    confidence=e.confidence,
                    dwell_seconds=e.dwell_seconds,
                )
            )

    def close(self) -> None:
        self._f.close()


class VideoSink:
    """Writes the annotated frames to an .mp4 file (OpenCV imported lazily)."""

    def __init__(self, path: str | Path, fps: float, size: tuple[int, int]) -> None:
        import cv2

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame) -> None:
        self._w.write(frame)

    def close(self) -> None:
        self._w.release()
