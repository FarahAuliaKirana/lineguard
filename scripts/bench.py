"""Per-stage speed benchmark: decode, detect+track, event logic, annotation.

    python scripts/bench.py --config configs/mot17-04.yaml --device 0 --frames 300
    python scripts/bench.py --config configs/mot17-04.yaml --device cpu --frames 100

Frames are decoded first, so "detect+track" is measured without disk I/O.
The first `--warmup` frames are excluded (CUDA kernels, cuDNN autotuning).
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np


def main() -> None:
    import cv2
    import torch
    from ultralytics import YOLO

    from lineguard.config import load_config
    from lineguard.counter import EventEngine
    from lineguard.pipeline import open_source
    from lineguard.viz import draw

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--model")
    args = ap.parse_args()

    cfg = load_config(args.config).with_overrides(device=args.device, imgsz=args.imgsz, model=args.model)
    info, frames = open_source(cfg.source, cfg.fps)
    t_dec, imgs = [], []
    for i, img in enumerate(frames):
        if i >= args.frames + args.warmup:
            break
        t = time.perf_counter()
        imgs.append(img)
        t_dec.append(time.perf_counter() - t)
    # re-time decoding honestly (the generator decodes lazily inside next())
    t0 = time.perf_counter()
    _, frames2 = open_source(cfg.source, cfg.fps)
    for i, _img in enumerate(frames2):
        if i >= 50:
            break
    decode_ms = (time.perf_counter() - t0) / 50 * 1000

    model = YOLO(cfg.model)
    cls_ids = [i for i, n in model.names.items() if n in cfg.classes]
    engine = EventEngine.from_config(cfg, info.fps)
    cuda = cfg.device != "cpu" and torch.cuda.is_available()
    t_trk, t_evt, t_viz = [], [], []
    for n, img in enumerate(imgs, start=1):
        if cuda:
            torch.cuda.synchronize()
        t = time.perf_counter()
        r = model.track(
            img,
            persist=True,
            tracker=cfg.tracker,
            classes=cls_ids,
            conf=cfg.conf,
            imgsz=cfg.imgsz,
            device=cfg.device,
            verbose=False,
        )[0]
        if cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        boxes = []
        if r.boxes is not None and r.boxes.id is not None:
            boxes = [
                (int(i), tuple(map(float, b)), "person", float(c))
                for i, b, c in zip(r.boxes.id.int().cpu(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu(), strict=True)
            ]
        engine.update(n, boxes)
        t2 = time.perf_counter()
        draw(img, cfg, engine, boxes, n)
        t3 = time.perf_counter()
        if n > args.warmup:
            t_trk.append(t1 - t)
            t_evt.append(t2 - t1)
            t_viz.append(t3 - t2)

    hw = torch.cuda.get_device_name(0) if cuda else (platform.processor() or "CPU")
    trk, evt, viz = (np.mean(x) * 1000 for x in (t_trk, t_evt, t_viz))
    print(
        f"{cfg.camera_id}  model={cfg.model} imgsz={cfg.imgsz} device={cfg.device} ({hw}), "
        f"{len(t_trk)} frames, torch {torch.__version__}, OpenCV {cv2.__version__}"
    )
    print(f"  decode JPEG     {decode_ms:7.1f} ms")
    print(f"  detect + track  {trk:7.1f} ms  ({1000 / trk:.1f} FPS)")
    print(f"  event logic     {evt:7.2f} ms")
    print(f"  annotation      {viz:7.1f} ms")
    total = decode_ms + trk + evt
    print(f"  pipeline without annotation: {total:.1f} ms = {1000 / total:.1f} FPS")


if __name__ == "__main__":
    main()
