"""Frame annotation: boxes, track ids, lines with direction arrow, zones and counters."""

from __future__ import annotations

import numpy as np

from lineguard.config import Config
from lineguard.counter import EventEngine
from lineguard.geometry import anchor_point

LINE_COLOR = (0, 215, 255)  # BGR amber
ZONE_COLOR = (255, 140, 0)
ALARM_COLOR = (0, 0, 255)


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(64, 255, size=3))


def draw(img: np.ndarray, cfg: Config, engine: EventEngine, boxes, frame: int) -> np.ndarray:
    import cv2

    out = img.copy()
    scale = max(out.shape[0] / 1080, 0.5)
    th = max(1, int(2 * scale))

    occupants: dict[str, set[int]] = {z.name: set(z.occupants()) for z in engine.zones}
    alarm_ids: set[int] = set()
    overlay = out.copy()
    for z in engine.zones:
        pts = np.array(z.polygon, dtype=np.int32)
        alarm = any(z.alarm_after_s is not None and z.dwell(t, frame) > z.alarm_after_s for t in occupants[z.name])
        if alarm:
            alarm_ids |= {t for t in occupants[z.name] if z.dwell(t, frame) > (z.alarm_after_s or 0)}
        color = ALARM_COLOR if alarm else ZONE_COLOR
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(out, [pts], True, color, th)
        x, y = pts[:, 0].min(), pts[:, 1].min()
        cv2.putText(
            out,
            f"{z.name}: {len(occupants[z.name])}",
            (int(x) + 5, int(y) + int(25 * scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7 * scale,
            color,
            th,
        )
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)

    for tid, box, _cls, _conf in boxes:
        x1, y1, x2, y2 = map(int, box)
        c = ALARM_COLOR if tid in alarm_ids else _color(tid)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, th)
        cv2.putText(out, str(tid), (x1, max(0, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, c, th)
        ax, ay = anchor_point(box, cfg.anchor)
        cv2.circle(out, (int(ax), int(ay)), max(2, th + 1), c, -1)

    for ln in engine.lines:
        a = tuple(map(int, ln.a))
        b = tuple(map(int, ln.b))
        cv2.line(out, a, b, LINE_COLOR, th + 1)
        # Arrow from the midpoint towards the positive ("in") side.
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        nx, ny = -dy / norm, dx / norm  # right-hand normal in image coordinates
        L = 40 * scale
        cv2.arrowedLine(out, (int(mx), int(my)), (int(mx + nx * L), int(my + ny * L)), LINE_COLOR, th, tipLength=0.35)
        label = f"{ln.name}  in {ln.counts['in']}  out {ln.counts['out']}"
        cv2.putText(
            out, label, (a[0] + 5, a[1] - int(10 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, LINE_COLOR, th + 1
        )

    cv2.putText(
        out,
        f"{cfg.camera_id}  frame {frame}",
        (10, int(30 * scale)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8 * scale,
        (255, 255, 255),
        th + 1,
    )
    return out
