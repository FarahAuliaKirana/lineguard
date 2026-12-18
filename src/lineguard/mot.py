"""MOTChallenge I/O: ground truth, seqinfo.ini and track files.

gt.txt columns: frame, id, x, y, w, h, flag, class, visibility (1-based frames,
top-left box). Only rows with flag == 1 and class == 1 (pedestrian) are used.
Track files written by LineGuard use the MOT result format:
frame, id, x, y, w, h, conf, -1, -1, -1.
"""

from __future__ import annotations

import configparser
from collections import defaultdict
from pathlib import Path

# frame -> list of (track_id, (x1, y1, x2, y2), confidence)
Tracks = dict[int, list[tuple[int, tuple[float, float, float, float], float]]]


def load_gt(path: str | Path, min_visibility: float = 0.0) -> Tracks:
    tracks: Tracks = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f = line.split(",")
        frame, tid = int(f[0]), int(f[1])
        x, y, w, h = map(float, f[2:6])
        flag, cls, vis = int(f[6]), int(f[7]), float(f[8])
        if flag != 1 or cls != 1 or vis < min_visibility:
            continue
        # GT has no score; the confidence slot carries the annotated visibility instead.
        tracks[frame].append((tid, (x, y, x + w, y + h), vis))
    return dict(tracks)


def read_tracks(path: str | Path) -> Tracks:
    tracks: Tracks = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        f = line.split(",")
        frame, tid = int(float(f[0])), int(float(f[1]))
        x, y, w, h, conf = map(float, f[2:7])
        tracks[frame].append((tid, (x, y, x + w, y + h), conf))
    return dict(tracks)


def write_tracks(path: str | Path, tracks: Tracks) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in sorted(tracks):
        for tid, (x1, y1, x2, y2), conf in tracks[frame]:
            rows.append(f"{frame},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{conf:.4f},-1,-1,-1")
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def read_seqinfo(seq_dir: str | Path) -> dict:
    """Parse seqinfo.ini of a MOT sequence folder (the folder holding img1/ and gt/)."""
    cp = configparser.ConfigParser()
    cp.read(Path(seq_dir) / "seqinfo.ini")
    s = cp["Sequence"]
    return {
        "name": s.get("name"),
        "fps": float(s.get("frameRate")),
        "length": int(s.get("seqLength")),
        "width": int(s.get("imWidth")),
        "height": int(s.get("imHeight")),
    }
