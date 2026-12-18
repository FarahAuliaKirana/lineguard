"""End-to-end evaluation without a model: cached tracks + synthetic GT on disk."""

import json

import pytest

from lineguard import cli
from lineguard.config import load_config
from lineguard.mot import write_tracks

CFG = """
camera_id: synth
source: {seq}
model: yolov8s.pt
tracker: bytetrack.yaml
conf: 0.25
imgsz: 1280
device: cpu
debounce: {{min_distance: 5, min_frames: 2}}
lines: [{{name: door, a: [0, 100], b: [200, 100]}}]
"""


def _walk(track_id, x, ys, start=1, w=20, h=60):
    """Boxes whose feet (bottom-center) follow the given y values."""
    return {start + i: [(track_id, (x - w / 2, y - h, x + w / 2, y), 0.9)] for i, y in enumerate(ys)}


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    seq = tmp_path / "SEQ"
    (seq / "gt").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=SEQ\nframeRate=30\nseqLength=40\nimWidth=200\nimHeight=200\n", encoding="utf-8"
    )
    # GT: person 1 walks down across the line (cross_in at frame 11); person 2 crosses while fully
    # occluded (visibility 0) and is never seen by the detector.
    rows = [f"{f},1,90,{y - 60},20,60,1,1,1.0" for f, y in zip(range(1, 21), range(60, 160, 5), strict=True)]
    rows += [f"{f},2,140,{y - 60},20,60,1,1,0.0" for f, y in zip(range(1, 21), range(60, 160, 5), strict=True)]
    (seq / "gt" / "gt.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    cfg_path = tmp_path / "synth.yaml"
    cfg_path.write_text(CFG.format(seq=seq.as_posix()), encoding="utf-8")

    monkeypatch.setattr(cli, "OUT", tmp_path / "outputs")
    cfg = load_config(cfg_path)
    # Predicted tracks: person 1 found with jitter around the line, plus a spurious track.
    pred = _walk(7, 100, [60, 70, 80, 90, 98, 103, 99, 104, 112, 120, 130])
    pred.update({f: pred.get(f, []) + b for f, b in _walk(9, 150, [150, 120, 95, 80, 70], start=25).items()})
    track_file = cli.OUT / "tracks" / "synth" / f"{cli._track_tag(cfg)}.txt"
    write_tracks(track_file, pred)
    track_file.with_suffix(".json").write_text(
        json.dumps({"frames": 40, "seconds": 1.0, "fps": 40.0, "hardware": "test"}), encoding="utf-8"
    )
    return cfg, seq / "gt" / "gt.txt"


def test_gt_reference_is_fixed():
    cfg = load_config("configs/mot17-04.yaml").with_overrides(anchor="center", min_distance=10.0, min_frames=3)
    ref = cli.gt_reference(cfg)
    assert (ref.anchor, ref.min_distance, ref.min_frames) == ("bottom_center", 0.0, 1)
    assert ref.lines == cfg.lines


def test_evaluate_config_end_to_end(setup):
    cfg, gt_path = setup
    s = cli.evaluate_config(cfg, gt_path, window=15)
    r = s["lines"]["door"]
    assert (r["gt_in"], r["pred_in"], r["gt_out"], r["pred_out"]) == (2, 1, 0, 1)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)  # strict: the hidden person is a miss
    assert (r["vis_gt"], r["vis_tp"], r["vis_fn"]) == (1, 1, 0)  # visible-only: it is ignored
    a = cli.aggregate(s)
    assert (a["gt"], a["pred"], a["abs_err"], a["line_abs_err"]) == (2, 2, 0, 0)
    assert a["f1"] == pytest.approx(0.5)
    assert a["hardware"] == "test"


def test_debounce_suppresses_jitter_double_count(setup):
    cfg, gt_path = setup
    s = cli.evaluate_config(cfg.with_overrides(min_distance=0.0, min_frames=1), gt_path, window=15)
    r = s["lines"]["door"]
    assert r["pred_out"] == 2  # jitter at the line + the spurious track
    assert cli.evaluate_config(cfg, gt_path, window=15)["lines"]["door"]["pred_out"] == 1


def test_parser_has_all_commands():
    p = cli.build_parser()
    for argv in (
        ["run", "--config", "c.yaml"],
        ["eval", "--config", "c.yaml", "--gt", "g.txt"],
        ["ablate", "--configs", "a.yaml", "--gts", "g.txt"],
        ["report", "--configs", "a.yaml", "--gts", "g.txt", "--roles", "x"],
        ["download-mot17"],
        ["api"],
    ):
        assert callable(p.parse_args(argv).func)
