"""Render the missed (FN) and false (FP) crossing events of the final config.

For each error, the frame of the event is cropped around the anchor point with:
predicted boxes + ids (colour), GT boxes (white), and the counting line (amber).

    python scripts/failure_cases.py --config configs/mot17-04.yaml --gt .../gt.txt --out docs/failures_mot17-04.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from lineguard.cli import MIN_GT_VISIBILITY, evaluate_config, get_tracks
from lineguard.config import load_config
from lineguard.counter import Event
from lineguard.evaluate import match_events
from lineguard.mot import load_gt

CROP = 420


def _crop(img, cx, cy, size=CROP):
    h, w = img.shape[:2]
    x0 = int(np.clip(cx - size / 2, 0, w - size))
    y0 = int(np.clip(cy - size / 2, 0, h - size))
    return img[y0 : y0 + size, x0 : x0 + size]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max", type=int, default=6)
    args = ap.parse_args()

    cfg = load_config(args.config)
    s = evaluate_config(cfg, args.gt, 15)
    pred = [Event(**e) for e in s["_events"]["pred"] if e["event_type"].startswith("cross_")]
    gt = [Event(**e) for e in s["_events"]["gt"] if e["event_type"].startswith("cross_")]
    m = match_events(pred, gt, 15)
    tracks, _ = get_tracks(cfg)
    gtt = load_gt(args.gt)
    img_dir = Path(cfg.source) / "img1"
    lines = {ln.name: ln for ln in cfg.lines}

    cases = [("FN", e, gtt) for e in m.false_negatives] + [("FP", e, tracks) for e in m.false_positives]
    tiles = []
    for kind, e, src in cases[: args.max]:
        img = cv2.imread(str(img_dir / f"{e.frame:06d}.jpg"))
        ln = lines[e.name]
        cv2.line(img, tuple(map(int, ln.a)), tuple(map(int, ln.b)), (0, 215, 255), 3)
        for _tid, (x1, y1, x2, y2), _v in gtt.get(e.frame, []):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 255), 1)
        for tid, (x1, y1, x2, y2), _c in tracks.get(e.frame, []):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (80, 220, 80), 2)
            cv2.putText(img, str(tid), (int(x1), int(y1) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 80), 2)
        box = next((b for t, b, _ in src.get(e.frame, []) if t == e.track_id), None)
        cx, cy = ((box[0] + box[2]) / 2, box[3]) if box else ((ln.a[0] + ln.b[0]) / 2, (ln.a[1] + ln.b[1]) / 2)
        if box:
            cv2.circle(img, (int(cx), int(cy)), 7, (0, 0, 255), -1)
        tile = _crop(img, cx, cy).copy()
        vis = f" vis {e.confidence:.2f}" if kind == "FN" and e.confidence is not None else ""
        label = f"{kind} {e.event_type} '{e.name}' f{e.frame}{vis}"
        cv2.rectangle(tile, (0, 0), (CROP, 26), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        tiles.append(tile)
        print(label, f"(GT visibility threshold for 'visible' metrics: {MIN_GT_VISIBILITY})")
    if not tiles:
        print("no errors")
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), np.vstack(rows))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
