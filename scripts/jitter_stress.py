"""Jitter stress test for the line-crossing hysteresis.

Takes the clean MOT17 ground-truth tracks, adds Gaussian noise (sigma pixels) to
every box corner independently per frame, which mimics a jittery detector, and
compares the crossings found on the noisy tracks with those on the clean ones.
Track identities are kept, so any difference comes from the counting logic only.

    python scripts/jitter_stress.py --configs configs/mot17-0{2,4,9}.yaml --gts .../gt.txt ...
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lineguard.config import load_config
from lineguard.counter import events_from_tracks
from lineguard.evaluate import match_events
from lineguard.mot import load_gt, read_seqinfo

SETTINGS = [
    ("off", 0.0, 1, False),
    ("off, no once-per-direction", 0.0, 1, True),
    ("mild (5 px, 2 frames)", 5.0, 2, False),
    ("strong (10 px, 3 frames)", 10.0, 3, False),
]


def jitter(tracks: dict, sigma: float, rng: np.random.Generator) -> dict:
    out = {}
    for f, boxes in tracks.items():
        out[f] = [(tid, tuple(np.asarray(box) + rng.normal(0, sigma, 4)), c) for tid, box, c in boxes]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--gts", nargs="+", required=True)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("outputs/jitter.md"))
    args = ap.parse_args()

    # name -> sigma -> [tp, fp, fn] summed over sequences and seeds
    acc: dict[str, dict[float, np.ndarray]] = {s[0]: {sg: np.zeros(3) for sg in args.sigmas} for s in SETTINGS}
    total_ref = 0
    for cfg_path, gt_path in zip(args.configs, args.gts, strict=True):
        cfg = load_config(cfg_path).with_overrides(anchor="bottom_center")
        fps = read_seqinfo(Path(gt_path).parent.parent)["fps"]
        gt = load_gt(gt_path)
        ref = events_from_tracks(gt, cfg.with_overrides(min_distance=0.0, min_frames=1), fps)
        ref = [e for e in ref if e.event_type.startswith("cross_")]
        total_ref += len(ref) * args.seeds
        for sigma in args.sigmas:
            for seed in range(args.seeds):
                noisy = jitter(gt, sigma, np.random.default_rng(seed)) if sigma else gt
                for name, md, mf, unlimited in SETTINGS:
                    c = cfg.with_overrides(min_distance=md, min_frames=mf)
                    evs = _events(noisy, c, fps, unlimited)
                    m = match_events(evs, ref, window=15)
                    acc[name][sigma] += (m.tp, m.fp, m.fn)

    lines = [
        f"Reference: {total_ref // args.seeds} GT crossings over {len(args.configs)} sequences; "
        f"{args.seeds} noise seeds per sigma. Cells: false crossings per seed / event F1.",
        "",
        "| Debounce | " + " | ".join(f"σ = {s:g} px" for s in args.sigmas) + " |",
        "|---|" + "---:|" * len(args.sigmas),
    ]
    for name, *_ in SETTINGS:
        cells = []
        for sigma in args.sigmas:
            tp, fp, fn = acc[name][sigma]
            f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
            cells.append(f"{fp / args.seeds:.1f} FP / F1 {f1:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _events(tracks, cfg, fps, unlimited: bool):
    if not unlimited:
        return [e for e in events_from_tracks(tracks, cfg, fps) if e.event_type.startswith("cross_")]
    from lineguard.counter import EventEngine

    engine = EventEngine.from_config(cfg.with_overrides(zones=()), fps)
    for ln in engine.lines:
        ln.once_per_direction = False
    evs = []
    for f in range(min(tracks), max(tracks) + 1):
        evs += engine.update(f, [(tid, box, "person", c) for tid, box, c in tracks.get(f, [])])
    return evs


if __name__ == "__main__":
    main()
