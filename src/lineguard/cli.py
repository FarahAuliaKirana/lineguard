"""Command line interface: run, eval, ablate, download-mot17, api."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from lineguard.config import Config, load_config
from lineguard.counter import events_from_tracks
from lineguard.evaluate import summarize
from lineguard.mot import load_gt, read_seqinfo, read_tracks, write_tracks

OUT = Path("outputs")


def _hardware(device: str | None) -> str:
    try:
        import torch

        if device != "cpu" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return platform.processor() or platform.machine()


def _overrides(args: argparse.Namespace) -> dict:
    o = {k: getattr(args, k, None) for k in ("model", "tracker", "conf", "anchor", "device", "imgsz")}
    if getattr(args, "source", None):
        o["source"] = args.source
    if getattr(args, "no_debounce", False):
        o["min_distance"], o["min_frames"] = 0.0, 1
    return o


def _track_tag(cfg: Config) -> str:
    return f"{Path(cfg.model).stem}_{Path(cfg.tracker).stem}_conf{cfg.conf:g}_img{cfg.imgsz}_{cfg.device or 'auto'}"


# ---------------------------------------------------------------- run


def cmd_run(args: argparse.Namespace) -> None:
    from lineguard import pipeline
    from lineguard.sinks import CSVSink, EventClock, SQLSink, VideoSink

    cfg = load_config(args.config).with_overrides(**_overrides(args))
    info, _ = pipeline.open_source(cfg.source, cfg.fps)
    clock = EventClock(info.fps)
    out_dir = OUT / "runs" / cfg.camera_id
    sinks = [CSVSink(out_dir / "events.csv", cfg.camera_id, clock)]
    if args.db:
        from lineguard.db import get_engine

        sinks.append(SQLSink(get_engine(args.db_url), cfg.camera_id, clock))
    video = VideoSink(out_dir / "annotated.mp4", info.fps, (info.width, info.height)) if args.save_video else None

    def on_events(evts):
        for s in sinks:
            s.write(evts)

    res = pipeline.run(cfg, on_events=on_events, on_frame=video.write if video else None, max_frames=args.max_frames)
    for s in sinks:
        s.close()
    if video:
        video.close()
    print(f"\n{res.frames} frames in {res.seconds:.1f}s = {res.fps:.1f} FPS on {_hardware(cfg.device)}")
    for name, c in res.counts.items():
        print(f"  line {name}: in={c['in']} out={c['out']}")
    print(f"  events: {len(res.events)} -> {out_dir / 'events.csv'}" + ("  (+ database)" if args.db else ""))
    if video:
        print(f"  video: {out_dir / 'annotated.mp4'}")


# ---------------------------------------------------------------- eval


def get_tracks(cfg: Config, refresh: bool = False) -> tuple[dict, dict]:
    """Model tracks for a config, cached on disk by (model, tracker, conf, imgsz, device)."""
    path = OUT / "tracks" / cfg.camera_id / f"{_track_tag(cfg)}.txt"
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and not refresh:
        return read_tracks(path), json.loads(meta_path.read_text(encoding="utf-8"))
    from lineguard import pipeline

    print(f"Tracking {cfg.camera_id} with {_track_tag(cfg)} ...")
    res = pipeline.run(cfg.with_overrides(min_distance=0.0, min_frames=1), progress=True)
    meta = {"frames": res.frames, "seconds": res.seconds, "fps": res.fps, "hardware": _hardware(cfg.device)}
    write_tracks(path, res.tracks)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return res.tracks, meta


MIN_GT_VISIBILITY = 0.25  # fixed on MOT17-02 before looking at the test sequences


def gt_reference(cfg: Config) -> Config:
    """The fixed definition of a ground-truth event.

    Annotated tracks are smooth, so GT needs no debounce, and a person crosses a
    floor line with their feet. Keeping this fixed means ablating the anchor or
    the debounce changes only the predictions, never the answer key.
    """
    return cfg.with_overrides(anchor="bottom_center", min_distance=0.0, min_frames=1)


def evaluate_config(cfg: Config, gt_path: str | Path, window: int, refresh: bool = False) -> dict:
    seq_dir = Path(gt_path).parent.parent
    fps = cfg.fps or read_seqinfo(seq_dir)["fps"]
    tracks, meta = get_tracks(cfg, refresh)
    pred = events_from_tracks(tracks, cfg, fps)
    gt = events_from_tracks(load_gt(gt_path), gt_reference(cfg), fps)
    s = summarize(pred, gt, window, [ln.name for ln in cfg.lines], [z.name for z in cfg.zones], MIN_GT_VISIBILITY)
    s.update(
        camera_id=cfg.camera_id,
        model=cfg.model,
        tracker=cfg.tracker,
        conf=cfg.conf,
        imgsz=cfg.imgsz,
        anchor=cfg.anchor,
        debounce=cfg.debounce,
        min_distance=cfg.min_distance,
        min_frames=cfg.min_frames,
        speed=meta,
    )
    s["_events"] = {"pred": [e.to_dict() for e in pred], "gt": [e.to_dict() for e in gt]}
    return s


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def aggregate(s: dict) -> dict:
    """Totals over all lines of a sequence (strict and visible-GT metrics) plus zone-enter F1."""
    L = list(s["lines"].values())
    gt_t, pr_t = sum(r["gt_total"] for r in L), sum(r["pred_total"] for r in L)
    tp, fp, fn = (sum(r[k] for r in L) for k in ("tp", "fp", "fn"))
    vtp, vfp, vfn = (sum(r[f"vis_{k}"] for r in L) for k in ("tp", "fp", "fn"))
    Z = list(s["zones"].values())
    ztp, zfp, zfn = (sum(z[k] for z in Z) for k in ("tp", "fp", "fn"))
    return dict(
        gt=gt_t,
        pred=pr_t,
        abs_err=abs(pr_t - gt_t),
        rel_err=abs(pr_t - gt_t) / gt_t if gt_t else None,
        line_abs_err=sum(r["abs_err_total"] for r in L),  # per-line errors cannot cancel out
        precision=tp / (tp + fp) if tp + fp else 1.0,
        recall=tp / (tp + fn) if tp + fn else 1.0,
        f1=_f1(tp, fp, fn),
        vis_gt=sum(r["vis_gt"] for r in L),
        vis_f1=_f1(vtp, vfp, vfn),
        zone_gt=sum(z["gt_enter"] for z in Z),
        zone_pred=sum(z["pred_enter"] for z in Z),
        zone_f1=_f1(ztp, zfp, zfn) if Z else None,
        fps=s["speed"]["fps"],
        hardware=s["speed"]["hardware"],
    )


def _print_summary(s: dict) -> None:
    print(
        f"\n== {s['camera_id']}  model={s['model']} tracker={s['tracker']} conf={s['conf']} "
        f"anchor={s['anchor']} debounce={s['debounce']}  (±{s['window']} frames, "
        f"visible = GT visibility >= {s['min_gt_visibility']})"
    )
    for name, r in s["lines"].items():
        rel = f"{r['rel_err_total']:.1%}" if r["rel_err_total"] is not None else "n/a"
        print(
            f"  line {name}: GT in/out {r['gt_in']}/{r['gt_out']}  pred {r['pred_in']}/{r['pred_out']}  "
            f"|err| {r['abs_err_total']} ({rel})  P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f}  "
            f"| visible GT {r['vis_gt']} F1 {r['vis_f1']:.3f}"
        )
    for name, r in s["zones"].items():
        print(
            f"  zone {name}: enters GT {r['gt_enter']} pred {r['pred_enter']}  P {r['precision']:.3f} "
            f"R {r['recall']:.3f} F1 {r['f1']:.3f}  | visible F1 {r['vis_f1']:.3f}"
        )
    a = aggregate(s)
    rel = f"{a['rel_err']:.1%}" if a["rel_err"] is not None else "n/a"
    print(
        f"  ALL LINES: GT {a['gt']} pred {a['pred']} |err| {a['abs_err']} ({rel})  "
        f"F1 {a['f1']:.3f}  visible-GT F1 {a['vis_f1']:.3f}"
    )
    sp = s["speed"]
    print(f"  speed: {sp['fps']:.1f} FPS end-to-end on {sp['hardware']} ({sp['frames']} frames)")


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = load_config(args.config).with_overrides(**_overrides(args))
    s = evaluate_config(cfg, args.gt, args.window, args.refresh)
    _print_summary(s)
    tag = f"{cfg.camera_id}__{_track_tag(cfg)}__{cfg.anchor}_md{cfg.min_distance:g}_mf{cfg.min_frames}"
    out = OUT / "eval" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")
    print(f"  saved {out}")


# ---------------------------------------------------------------- ablation / report


ABLATIONS: list[tuple[str, str, dict]] = [
    ("final config", "-", {}),
    ("model", "yolov8n", {"model": "yolov8n.pt"}),
    ("model", "yolov8s", {"model": "yolov8s.pt"}),
    ("tracker", "ByteTrack (buffer 30)", {"tracker": "bytetrack.yaml"}),
    ("tracker", "ByteTrack (buffer 90)", {"tracker": "configs/trackers/bytetrack_long.yaml"}),
    ("tracker", "BoT-SORT", {"tracker": "botsort.yaml"}),
    ("anchor", "bottom_center", {"anchor": "bottom_center"}),
    ("anchor", "center", {"anchor": "center"}),
    ("debounce", "off", {"min_distance": 0.0, "min_frames": 1}),
    ("debounce", "mild (5 px, 2 frames)", {"min_distance": 5.0, "min_frames": 2}),
    ("debounce", "strong (10 px, 3 frames)", {"min_distance": 10.0, "min_frames": 3}),
    ("conf", "0.1", {"conf": 0.1}),
    ("conf", "0.25", {"conf": 0.25}),
    ("conf", "0.4", {"conf": 0.4}),
    ("conf", "0.5", {"conf": 0.5}),
]

_HEADER = [
    "| Sequence | Factor | Value | GT crossings | Predicted | Abs. error | Rel. error | Event P | Event R | "
    "Event F1 | Visible-GT F1 | Zone-enter F1 |",
    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]


def _md_row(seq: str, factor: str, value: str, a: dict) -> str:
    rel = f"{a['rel_err']:.1%}" if a["rel_err"] is not None else "n/a"
    zf = f"{a['zone_f1']:.3f}" if a["zone_f1"] is not None else "-"
    return (
        f"| {seq} | {factor} | {value} | {a['gt']} | {a['pred']} | {a['abs_err']} | {rel} | "
        f"{a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | {a['vis_f1']:.3f} | {zf} |"
    )


def cmd_ablate(args: argparse.Namespace) -> None:
    rows, md = [], list(_HEADER)
    for cfg_path, gt_path in zip(args.configs, args.gts, strict=True):
        base = load_config(cfg_path)
        for factor, value, ov in ABLATIONS:
            s = evaluate_config(base.with_overrides(**ov), gt_path, args.window)
            a = aggregate(s)
            rows.append(dict(seq=base.camera_id, factor=factor, value=value, **a))
            md.append(_md_row(base.camera_id, factor, value, a))
            print(
                f"{base.camera_id:9s} {factor:12s} {value:22s} GT {a['gt']:3d} pred {a['pred']:3d} "
                f"F1 {a['f1']:.3f} visF1 {a['vis_f1']:.3f}",
                flush=True,
            )
    out = OUT / "ablation.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "ablation.json").write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out}")


def cmd_report(args: argparse.Namespace) -> None:
    """Results table for the final config on every sequence (one row each)."""
    rows = [
        "| Sequence | Role | GT crossings | Predicted | Total error | Σ per-line error | Event F1 | Visible-GT F1 | "
        "Zone enters GT / pred | Zone-enter F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    data = []
    for cfg_path, gt_path, role in zip(args.configs, args.gts, args.roles, strict=True):
        cfg = load_config(cfg_path)
        a = aggregate(evaluate_config(cfg, gt_path, args.window))
        data.append(dict(seq=cfg.camera_id, role=role, **a))
        rel = f"{a['rel_err']:.1%}" if a["rel_err"] is not None else "n/a"
        zf = f"{a['zone_f1']:.3f}" if a["zone_f1"] is not None else "-"
        rows.append(
            f"| {cfg.camera_id} | {role} | {a['gt']} | {a['pred']} | {a['abs_err']} ({rel}) | "
            f"{a['line_abs_err']} ({a['line_abs_err'] / a['gt']:.1%}) | {a['f1']:.3f} | "
            f"{a['vis_f1']:.3f} | {a['zone_gt']} / {a['zone_pred']} | {zf} |"
        )
    out = OUT / "results.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    print("\n".join(rows))
    print(f"\nSaved {out}")


# ---------------------------------------------------------------- misc


def cmd_download(args: argparse.Namespace) -> None:
    from lineguard.download import DEFAULT_SEQUENCES, download

    download(args.out, tuple(args.sequences or DEFAULT_SEQUENCES))


def cmd_api(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("lineguard.api:app_factory", factory=True, host=args.host, port=args.port)


DEMO_DB = "sqlite:///outputs/demo.db"


def _demo_engine(url: str | None):
    from lineguard.db import get_engine

    if url is None:
        OUT.mkdir(parents=True, exist_ok=True)
        url = DEMO_DB
    return get_engine(url)


def cmd_demo_db(args: argparse.Namespace) -> None:
    from lineguard.demo_data import seed

    n = seed(_demo_engine(args.db_url))
    print(f"wrote {n} synthetic events (cameras demo-gate, demo-canteen, demo-warehouse) to {args.db_url or DEMO_DB}")


def cmd_ask(args: argparse.Namespace) -> None:
    from datetime import datetime

    from lineguard.agent import Agent
    from lineguard.llm import model_from_env

    engine = _demo_engine(args.db_url) if args.demo else _db_engine(args.db_url)
    if args.demo:
        from lineguard.demo_data import NOW, seed

        seed(engine)
        now = NOW
    else:
        now = datetime.fromisoformat(args.now) if args.now else None
    res = Agent(engine, model_from_env(args.provider, args.model)).ask(args.question, now=now)
    for c in res.tool_calls:
        if c.name != "final_answer":
            print(f"  -> {c.name}({json.dumps(c.arguments)})" + (f"  ERROR {c.error}" if c.error else ""))
    print(res.answer or res.error or "(no answer)")
    print(f"[{res.model} | {res.steps} steps | {res.latency_s} s]")


def _db_engine(url: str | None):
    from lineguard.db import get_engine

    return get_engine(url)


def cmd_ask_eval(args: argparse.Namespace) -> None:
    from lineguard import ask_eval
    from lineguard.agent import Agent
    from lineguard.demo_data import generate, seed

    evts = generate()
    questions = ask_eval.build_questions(evts)
    if args.export:
        args.export.parent.mkdir(parents=True, exist_ok=True)
        args.export.write_text("".join(json.dumps(q, default=str) + "\n" for q in questions), encoding="utf-8")
        print(f"wrote {len(questions)} questions to {args.export}")
        return
    from lineguard.llm import model_from_env

    if args.only:
        only = {x.strip() for arg in args.only for x in arg.split(",") if x.strip()}
        questions = [q for q in questions if q["id"] in only or q["category"] in only]
        if not questions:
            raise SystemExit(f"--only matched no question id or category: {sorted(only)}")
    engine = _demo_engine(args.db_url)
    seed(engine, evts)
    agent = Agent(engine, model_from_env(args.provider, args.model))

    def progress(i, n, q, ok, why):
        print(f"[{i:2d}/{n}] {'PASS' if ok else 'FAIL'} {q['id']} {q['category']:<14} {why}", flush=True)

    if args.retry_errors:
        previous = json.loads(args.retry_errors.read_text(encoding="utf-8"))["rows"]
        failed = [r for r in previous if ask_eval.is_infra_error(r)]
        print(f"re-running {len(failed)} questions lost to rate limits or network errors")
        retried = ask_eval.run(agent, failed, progress=progress)
        rows = ask_eval.merge_retry(previous, retried)
    else:
        rows = ask_eval.run(agent, questions, progress=progress)
    # a subset run gets its own file so it never overwrites the full report
    path, s = ask_eval.write_report(rows, OUT, suffix="_subset" if args.only else "")
    print(json.dumps(s, indent=2))
    print(f"report: {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lineguard", description="People counting and zone alerts for CCTV.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_overrides(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", required=True)
        sp.add_argument("--model")
        sp.add_argument("--tracker", help="bytetrack.yaml or botsort.yaml")
        sp.add_argument("--conf", type=float)
        sp.add_argument("--imgsz", type=int)
        sp.add_argument("--anchor", choices=["bottom_center", "center"])
        sp.add_argument("--device", help="0, cpu, ...")
        sp.add_argument("--no-debounce", action="store_true")

    r = sub.add_parser("run", help="run the pipeline on a video, webcam or RTSP stream")
    add_overrides(r)
    r.add_argument("--source", help="override config source: file, folder, webcam index or rtsp:// URL")
    r.add_argument("--save-video", action="store_true")
    r.add_argument("--db", action="store_true", help="also write events to the database")
    r.add_argument("--db-url", help="default: $LINEGUARD_DB_URL")
    r.add_argument("--max-frames", type=int)
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("eval", help="evaluate against MOT ground truth")
    add_overrides(e)
    e.add_argument("--gt", required=True)
    e.add_argument("--window", type=int, default=15)
    e.add_argument("--refresh", action="store_true", help="ignore cached tracks")
    e.set_defaults(func=cmd_eval)

    a = sub.add_parser("ablate", help="one-factor-at-a-time ablation over several sequences")
    a.add_argument("--configs", nargs="+", required=True)
    a.add_argument("--gts", nargs="+", required=True)
    a.add_argument("--window", type=int, default=15)
    a.set_defaults(func=cmd_ablate)

    rp = sub.add_parser("report", help="results table of the final configs")
    rp.add_argument("--configs", nargs="+", required=True)
    rp.add_argument("--gts", nargs="+", required=True)
    rp.add_argument("--roles", nargs="+", required=True, help="e.g. tuning held-out held-out")
    rp.add_argument("--window", type=int, default=15)
    rp.set_defaults(func=cmd_report)

    d = sub.add_parser("download-mot17", help="download the static-camera MOT17 train sequences")
    from lineguard.download import default_data_dir

    d.add_argument("--out", type=Path, default=default_data_dir())
    d.add_argument("--sequences", nargs="+")
    d.set_defaults(func=cmd_download)

    s = sub.add_parser("api", help="serve the FastAPI app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_api)

    dd = sub.add_parser("demo-db", help="write a synthetic week of events for three demo cameras")
    dd.add_argument("--db-url", help=f"default: {DEMO_DB}")
    dd.set_defaults(func=cmd_demo_db)

    def add_llm(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--provider", help="ollama, groq, gemini, deepseek, openrouter (default: $LINEGUARD_LLM_PROVIDER)"
        )
        sp.add_argument("--model", help="default: $LINEGUARD_LLM_MODEL or the provider default")
        sp.add_argument("--db-url")

    ak = sub.add_parser("ask", help="ask a question about the events in natural language")
    ak.add_argument("question")
    add_llm(ak)
    ak.add_argument("--demo", action="store_true", help="use the synthetic demo database (time frozen at its 'now')")
    ak.add_argument("--now", help="reference time, e.g. 2026-12-14T10:00 (default: current time)")
    ak.set_defaults(func=cmd_ask)

    ae = sub.add_parser("ask-eval", help="evaluate Ask LineGuard on questions with computed answers")
    add_llm(ae)
    ae.add_argument("--only", nargs="+", help="question ids or categories")
    ae.add_argument("--export", type=Path, help="only write the question set (JSONL) and exit")
    ae.add_argument(
        "--retry-errors",
        type=Path,
        help="a previous ask_eval_*.json: re-run only its questions lost to rate limits or network errors",
    )
    ae.set_defaults(func=cmd_ask_eval)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # LLM answers may contain characters a cp1252 console lacks
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    args.func(args)
