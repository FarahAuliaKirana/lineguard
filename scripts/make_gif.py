"""Cut a short, small GIF for the README from an annotated video.

python scripts/make_gif.py outputs/runs/mot17-04/annotated.mp4 docs/demo.gif --start 5 --seconds 6
"""

from __future__ import annotations

import argparse

import cv2
import imageio.v2 as imageio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--fps", type=float, default=10.0, help="GIF frame rate")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / args.fps))
    first = int(args.start * src_fps)
    last = first + int(args.seconds * src_fps)
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= last:
            break
        if i >= first and (i - first) % step == 0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (args.width, int(h * args.width / w)), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    imageio.mimsave(args.out, frames, duration=1000 / args.fps, loop=0)
    print(f"{len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
