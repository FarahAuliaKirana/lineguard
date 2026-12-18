"""Planar geometry helpers in image coordinates (x right, y down)."""

from __future__ import annotations

from collections.abc import Sequence

Point = tuple[float, float]


def cross(a: Point, b: Point, p: Point) -> float:
    """Z of (b - a) x (p - a). Its sign says which side of line a->b the point p is on."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def signed_distance(a: Point, b: Point, p: Point) -> float:
    """Perpendicular distance from p to the infinite line a->b, signed like `cross`."""
    length = ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
    if length == 0:
        raise ValueError("degenerate line: a == b")
    return cross(a, b, p) / length


def side(a: Point, b: Point, p: Point, eps: float = 0.0) -> int:
    """+1 / -1 for the two sides of line a->b, 0 when within `eps` pixels of it."""
    d = signed_distance(a, b, p)
    if d > eps:
        return 1
    if d < -eps:
        return -1
    return 0


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """True if segment p1-p2 touches segment q1-q2 (endpoints included)."""
    d1 = cross(q1, q2, p1)
    d2 = cross(q1, q2, p2)
    d3 = cross(p1, p2, q1)
    d4 = cross(p1, p2, q2)
    if ((d1 > 0 > d2) or (d1 < 0 < d2)) and ((d3 > 0 > d4) or (d3 < 0 < d4)):
        return True

    def on_segment(a: Point, b: Point, c: Point) -> bool:
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    return (
        (d1 == 0 and on_segment(q1, q2, p1))
        or (d2 == 0 and on_segment(q1, q2, p2))
        or (d3 == 0 and on_segment(p1, p2, q1))
        or (d4 == 0 and on_segment(p1, p2, q2))
    )


def point_in_polygon(p: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting (even-odd rule). Points exactly on an edge may go either way."""
    x, y = p
    inside = False
    n = len(polygon)
    if n < 3:
        raise ValueError("polygon needs at least 3 vertices")
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_at_y = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_at_y:
                inside = not inside
        j = i
    return inside


def anchor_point(box_xyxy: Sequence[float], mode: str = "bottom_center") -> Point:
    """Reference point of a bounding box: feet position (bottom_center) or box center."""
    x1, y1, x2, y2 = box_xyxy[:4]
    cx = (x1 + x2) / 2
    if mode == "bottom_center":
        return (cx, float(y2))
    if mode == "center":
        return (cx, (y1 + y2) / 2)
    raise ValueError(f"unknown anchor mode: {mode!r}")
