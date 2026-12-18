from pathlib import Path

import pytest

from lineguard.config import load_config

CONFIGS = sorted(Path(__file__).parent.parent.glob("configs/*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_load(path):
    cfg = load_config(path)
    assert cfg.camera_id
    assert cfg.lines or cfg.zones
    for ln in cfg.lines:
        assert ln.a != ln.b
    for z in cfg.zones:
        assert len(z.polygon) >= 3


def _write(tmp_path, text):
    p = tmp_path / "cam.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_env_expansion_with_default_and_override(tmp_path, monkeypatch):
    p = _write(tmp_path, "camera_id: c\nsource: ${LG_TEST_DIR:-data}/seq\n")
    monkeypatch.delenv("LG_TEST_DIR", raising=False)
    assert load_config(p).source == "data/seq"
    monkeypatch.setenv("LG_TEST_DIR", "/mnt/x")
    assert load_config(p).source == "/mnt/x/seq"


def test_debounce_lines_zones_and_unknown_keys(tmp_path):
    p = _write(
        tmp_path,
        """
camera_id: c
source: "0"
device: 0
conf: 0.4
debounce: {min_distance: 5, min_frames: 2}
lines: [{name: door, a: [0, 10], b: [100, 10]}]
zones: [{name: z, polygon: [[0, 0], [1, 0], [1, 1]], alarm_after_s: 3}]
notes: free text
""",
    )
    cfg = load_config(p)
    assert (cfg.min_distance, cfg.min_frames, cfg.debounce) == (5.0, 2, True)
    assert cfg.device == "0" and cfg.conf == 0.4
    assert cfg.lines[0].a == (0.0, 10.0)
    assert cfg.zones[0].alarm_after_s == 3
    assert cfg.extra == {"notes": "free text"}


def test_no_debounce_by_default_and_overrides_skip_none(tmp_path):
    cfg = load_config(_write(tmp_path, "camera_id: c\nsource: x\n"))
    assert cfg.debounce is False
    cfg2 = cfg.with_overrides(model=None, conf=0.5)
    assert cfg2.model == cfg.model and cfg2.conf == 0.5
