"""Draw ground-truth foot trajectories on the first frame of a MOT sequence.

Used to place virtual lines and zones where people actually walk, and to draw
the configured lines/zones on top for a sanity check.

    python scripts/plot_trajectories.py <seq_dir> [--config configs/x.yaml] --out docs/x.jpg
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from lineguard.config import load_config
from lineguard.mot import load_gt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dir", type=Path)
    ap.add_argument("--config")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grid", type=int, default=100, help="grid spacing in px (0 = none)")
    args = ap.parse_args()

    img = cv2.imread(str(sorted((args.seq_dir / "img1").glob("*.jpg"))[0]))
    gt = load_gt(args.seq_dir / "gt" / "gt.txt")
    paths: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for frame in sorted(gt):
        for tid, (x1, _y1, x2, y2), _ in gt[frame]:
            paths[tid].append((int((x1 + x2) / 2), int(y2)))
    rng = np.random.default_rng(0)
    for _tid, pts in paths.items():
        c = tuple(int(v) for v in rng.integers(80, 255, 3))
        cv2.polylines(img, [np.array(pts, np.int32)], False, c, 2)
    if args.grid:
        h, w = img.shape[:2]
        for x in range(0, w, args.grid):
            cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1)
            cv2.putText(img, str(x), (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        for y in range(0, h, args.grid):
            cv2.line(img, (0, y), (w, y), (255, 255, 255), 1)
            cv2.putText(img, str(y), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    if args.config:
        cfg = load_config(args.config)
        for ln in cfg.lines:
            cv2.line(img, tuple(map(int, ln.a)), tuple(map(int, ln.b)), (0, 215, 255), 5)
            cv2.putText(img, ln.name, tuple(map(int, ln.a)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 215, 255), 3)
        for z in cfg.zones:
            cv2.polylines(img, [np.array(z.polygon, np.int32)], True, (255, 140, 0), 5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), img)
    print(f"{len(paths)} GT tracks -> {args.out}")


if __name__ == "__main__":
    main()
