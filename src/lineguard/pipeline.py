"""Video source -> YOLOv8 + tracker -> event engine -> sinks.

Heavy imports (cv2, ultralytics) happen inside functions so the rest of the
package works without them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lineguard.config import Config
from lineguard.counter import Event, EventEngine
from lineguard.mot import Tracks, read_seqinfo

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class SourceInfo:
    fps: float
    width: int
    height: int
    length: int | None  # None for live streams
    is_live: bool


def open_source(source: str, fps_override: float | None = None) -> tuple[SourceInfo, Iterator[np.ndarray]]:
    """Frames from a MOT image folder (img1/ or its parent), a video file, a webcam index or a URL."""
    import cv2

    p = Path(source)
    if p.is_dir():
        img_dir = p / "img1" if (p / "img1").is_dir() else p
        files = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXT)
        if not files:
            raise FileNotFoundError(f"no images in {img_dir}")
        seq_dir = img_dir.parent
        fps = fps_override or (read_seqinfo(seq_dir)["fps"] if (seq_dir / "seqinfo.ini").exists() else 30.0)
        h, w = cv2.imread(str(files[0])).shape[:2]

        def gen_images() -> Iterator[np.ndarray]:
            for f in files:
                yield cv2.imread(str(f))

        return SourceInfo(fps, w, h, len(files), False), gen_images()

    is_cam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_cam else source)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open source {source!r}")
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    is_live = is_cam or "://" in source

    def gen_video() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    return SourceInfo(fps, w, h, None if is_live or n <= 0 else n, is_live), gen_video()


@dataclass
class RunResult:
    events: list[Event]
    tracks: Tracks
    frames: int
    seconds: float
    info: SourceInfo
    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def run(
    cfg: Config,
    on_events: Callable[[list[Event]], None] | None = None,
    on_frame: Callable[[np.ndarray], None] | None = None,
    max_frames: int | None = None,
    progress: bool = True,
) -> RunResult:
    """Run detection + tracking + event logic over the configured source.

    Timing covers decode, inference, tracking, event logic and annotation (when
    `on_frame` is set): it is end-to-end FPS, not model-only FPS.
    """
    from ultralytics import YOLO

    info, frames = open_source(cfg.source, cfg.fps)
    model = YOLO(cfg.model)
    names = model.names
    class_ids = [i for i, n in names.items() if n in cfg.classes]
    engine = EventEngine.from_config(cfg, info.fps)
    all_events: list[Event] = []
    tracks: Tracks = {}

    t0 = time.perf_counter()
    n = 0
    for n, img in enumerate(frames, start=1):  # 1-based like MOT
        res = model.track(
            img,
            persist=True,
            tracker=cfg.tracker,
            classes=class_ids,
            conf=cfg.conf,
            iou=cfg.iou,
            imgsz=cfg.imgsz,
            device=cfg.device,
            verbose=False,
        )[0]
        boxes = []
        if res.boxes is not None and res.boxes.id is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.int().cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.int().cpu().numpy()
            boxes = [
                (int(t), tuple(map(float, b)), names[int(c)], float(s))
                for t, b, c, s in zip(ids, xyxy, clss, confs, strict=True)
            ]
        tracks[n] = [(t, b, s) for t, b, _, s in boxes]
        events = engine.update(n, boxes)
        all_events += events
        if on_events and events:
            on_events(events)
        if on_frame is not None:
            from lineguard.viz import draw

            on_frame(draw(img, cfg, engine, boxes, n))
        if progress and n % 100 == 0:
            el = time.perf_counter() - t0
            total = f"/{info.length}" if info.length else ""
            print(f"  frame {n}{total}  {n / el:.1f} FPS  events={len(all_events)}", flush=True)
        if max_frames and n >= max_frames:
            break
    tail = engine.flush()
    all_events += tail
    if on_events and tail:
        on_events(tail)
    seconds = time.perf_counter() - t0
    counts = {ln.name: dict(ln.counts) for ln in engine.lines}
    return RunResult(all_events, tracks, n, seconds, info, counts)
