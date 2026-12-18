"""Stateful line counting and zone monitoring per track id.

Both classes consume one frame at a time: ``update(frame, observations)`` where
each observation is ``(track_id, anchor_point, cls, confidence)``. They return
the events that frame produced. The same classes run on model tracks and on
ground-truth tracks, so the evaluation compares like with like.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field

from lineguard.geometry import Point, point_in_polygon, segments_intersect, signed_distance

Observation = tuple[int, Point, str, float]  # track_id, anchor point, class name, confidence


@dataclass(frozen=True)
class Event:
    frame: int
    track_id: int
    event_type: str  # cross_in | cross_out | zone_enter | zone_exit | zone_alarm
    name: str  # line or zone name
    cls: str = "person"
    confidence: float | None = None
    dwell_seconds: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _LineTrackState:
    side: int = 0  # committed side: +1, -1, or 0 before the first confident observation
    last_on_side: Point | None = None  # last point seen on the committed side, outside the dead band
    pending_side: int = 0
    pending_frames: int = 0
    counted: set[str] = field(default_factory=set)
    last_seen: int = 0


class LineCounter:
    """Counts crossings of a directed line segment a->b.

    Side convention (image coordinates, y down): the *positive* side is to the
    right of a->b as drawn on screen. Moving from the negative to the positive
    side is ``cross_in``; the reverse is ``cross_out``. Swap a and b to flip.

    Hysteresis: a point closer than ``min_distance`` pixels to the line is in a
    dead band and never changes the committed side. A side change must also hold
    for ``min_frames`` consecutive frames. The crossing only counts if the path
    from the last committed position to the new position intersects the
    *segment* a-b, not the line's extension. Each track counts at most once per
    direction (``once_per_direction``).
    """

    def __init__(
        self,
        name: str,
        a: Point,
        b: Point,
        min_distance: float = 0.0,
        min_frames: int = 1,
        once_per_direction: bool = True,
        max_age: int = 30,
    ) -> None:
        if a == b:
            raise ValueError("line endpoints must differ")
        self.name = name
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))
        self.min_distance = float(min_distance)
        self.min_frames = max(1, int(min_frames))
        self.once_per_direction = once_per_direction
        self.max_age = max_age
        self.counts = {"in": 0, "out": 0}
        self._tracks: dict[int, _LineTrackState] = {}

    def update(self, frame: int, observations: Iterable[Observation]) -> list[Event]:
        events: list[Event] = []
        for track_id, p, cls, conf in observations:
            st = self._tracks.setdefault(track_id, _LineTrackState())
            st.last_seen = frame
            d = signed_distance(self.a, self.b, p)
            if abs(d) < self.min_distance or d == 0:
                continue  # dead band: no information about the side
            s = 1 if d > 0 else -1
            if st.side == 0:
                st.side, st.last_on_side = s, p
                continue
            if s == st.side:
                st.pending_side, st.pending_frames = 0, 0
                st.last_on_side = p
                continue
            if st.pending_side != s:
                st.pending_side, st.pending_frames = s, 0
            st.pending_frames += 1
            if st.pending_frames < self.min_frames:
                continue
            # Confirmed side change.
            crossed_segment = st.last_on_side is not None and segments_intersect(st.last_on_side, p, self.a, self.b)
            direction = "in" if s > 0 else "out"
            st.side, st.last_on_side = s, p
            st.pending_side, st.pending_frames = 0, 0
            if not crossed_segment:
                continue
            if self.once_per_direction and direction in st.counted:
                continue
            st.counted.add(direction)
            self.counts[direction] += 1
            events.append(Event(frame, track_id, f"cross_{direction}", self.name, cls, conf))
        self._prune(frame)
        return events

    def _prune(self, frame: int) -> None:
        stale = [t for t, st in self._tracks.items() if frame - st.last_seen > self.max_age]
        for t in stale:
            del self._tracks[t]


@dataclass
class _ZoneTrackState:
    inside: bool = False
    pending: int = 0
    enter_frame: int = 0
    alarmed: bool = False
    last_seen: int = 0
    cls: str = "person"
    confidence: float | None = None
    new: bool = True  # no observation yet
    silent: bool = False  # current visit started inside the zone, so no zone_enter / zone_exit


class ZoneMonitor:
    """Emits zone_enter / zone_exit (with dwell time) and zone_alarm for a polygon.

    A state change must hold for ``min_frames`` consecutive frames. If
    ``alarm_after_s`` is set, a track inside the zone for longer than that gets
    one ``zone_alarm``. A track not seen for ``max_age`` frames while inside is
    closed with a ``zone_exit`` at its last seen frame.

    With ``entry_requires_outside``, a track whose *first* observation is already
    inside the zone does not produce ``zone_enter`` / ``zone_exit``: it is most
    likely a person whose previous track id was lost (an ID switch in a crowd),
    not someone walking in. Its dwell time and ``zone_alarm`` still apply.
    """

    def __init__(
        self,
        name: str,
        polygon: Sequence[Point],
        fps: float,
        alarm_after_s: float | None = None,
        min_frames: int = 1,
        max_age: int = 30,
        entry_requires_outside: bool = False,
    ) -> None:
        if len(polygon) < 3:
            raise ValueError("zone polygon needs at least 3 points")
        self.name = name
        self.polygon = [(float(x), float(y)) for x, y in polygon]
        self.fps = float(fps)
        self.alarm_after_s = alarm_after_s
        self.min_frames = max(1, int(min_frames))
        self.max_age = max_age
        self.entry_requires_outside = entry_requires_outside
        self._tracks: dict[int, _ZoneTrackState] = {}

    def occupants(self) -> list[int]:
        return [t for t, st in self._tracks.items() if st.inside]

    def dwell(self, track_id: int, frame: int) -> float:
        st = self._tracks.get(track_id)
        if st is None or not st.inside:
            return 0.0
        return (frame - st.enter_frame) / self.fps

    def update(self, frame: int, observations: Iterable[Observation]) -> list[Event]:
        events: list[Event] = []
        for track_id, p, cls, conf in observations:
            st = self._tracks.setdefault(track_id, _ZoneTrackState())
            st.last_seen, st.cls, st.confidence = frame, cls, conf
            now_inside = point_in_polygon(p, self.polygon)
            if st.new:
                st.new = False
                if now_inside and self.entry_requires_outside:
                    st.inside, st.enter_frame, st.silent = True, frame, True
            if now_inside == st.inside:
                st.pending = 0
            else:
                st.pending += 1
                if st.pending >= self.min_frames:
                    st.pending = 0
                    # Backdate to the first frame of the change so dwell is not biased by debounce.
                    change_frame = frame - self.min_frames + 1
                    if now_inside:
                        st.inside, st.enter_frame, st.alarmed, st.silent = True, change_frame, False, False
                        events.append(Event(change_frame, track_id, "zone_enter", self.name, cls, conf))
                    else:
                        st.inside = False
                        dwell = (change_frame - st.enter_frame) / self.fps
                        if not st.silent:
                            events.append(Event(change_frame, track_id, "zone_exit", self.name, cls, conf, dwell))
            if st.inside and not st.alarmed and self.alarm_after_s is not None:
                dwell = (frame - st.enter_frame) / self.fps
                if dwell > self.alarm_after_s:
                    st.alarmed = True
                    events.append(Event(frame, track_id, "zone_alarm", self.name, cls, conf, dwell))
        events.extend(self._expire(frame))
        return events

    def flush(self, frame: int) -> list[Event]:
        """Close every open visit at the end of the stream."""
        return self._expire(frame, force=True)

    def _expire(self, frame: int, force: bool = False) -> list[Event]:
        events: list[Event] = []
        for track_id, st in list(self._tracks.items()):
            if force or frame - st.last_seen > self.max_age:
                if st.inside and not st.silent:
                    dwell = (st.last_seen - st.enter_frame) / self.fps
                    events.append(Event(st.last_seen, track_id, "zone_exit", self.name, st.cls, st.confidence, dwell))
                del self._tracks[track_id]
        return events


class EventEngine:
    """All lines and zones of one camera, fed one frame of tracked boxes at a time."""

    def __init__(self, lines: list[LineCounter], zones: list[ZoneMonitor], anchor: str = "bottom_center"):
        self.lines = lines
        self.zones = zones
        self.anchor = anchor
        self.last_frame = 0

    @classmethod
    def from_config(cls, cfg, fps: float) -> EventEngine:  # cfg: lineguard.config.Config
        lines = [
            LineCounter(
                ln.name,
                ln.a,
                ln.b,
                min_distance=cfg.min_distance,
                min_frames=cfg.min_frames,
                max_age=cfg.max_age,
            )
            for ln in cfg.lines
        ]
        zones = [
            ZoneMonitor(
                z.name,
                z.polygon,
                fps=fps,
                alarm_after_s=z.alarm_after_s,
                min_frames=cfg.min_frames,
                max_age=cfg.max_age,
                entry_requires_outside=cfg.entry_requires_outside,
            )
            for z in cfg.zones
        ]
        return cls(lines, zones, cfg.anchor)

    def update(self, frame: int, boxes: Iterable[tuple[int, Sequence[float], str, float]]) -> list[Event]:
        """boxes: (track_id, (x1, y1, x2, y2), class name, confidence)."""
        from lineguard.geometry import anchor_point

        obs = [(tid, anchor_point(box, self.anchor), c, conf) for tid, box, c, conf in boxes]
        self.last_frame = frame
        events: list[Event] = []
        for m in (*self.lines, *self.zones):
            events += m.update(frame, obs)
        return events

    def flush(self) -> list[Event]:
        events: list[Event] = []
        for z in self.zones:
            events += z.flush(self.last_frame)
        return events


def events_from_tracks(tracks: dict, cfg, fps: float, cls: str = "person") -> list[Event]:
    """Run the event logic over a whole sequence of tracks (MOT `Tracks` mapping).

    Frames with no boxes are still fed, so lost-track timeouts behave as they do live.
    """
    engine = EventEngine.from_config(cfg, fps)
    events: list[Event] = []
    if not tracks:
        return events
    for frame in range(min(tracks), max(tracks) + 1):
        boxes = [(tid, box, cls, conf) for tid, box, conf in tracks.get(frame, [])]
        events += engine.update(frame, boxes)
    events += engine.flush()
    return events
