"""YAML configuration per camera / sequence."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

_ENV = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand_env(value: str) -> str:
    """Expand ${VAR} and ${VAR:-default}."""
    return _ENV.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)


@dataclass(frozen=True)
class LineSpec:
    name: str
    a: tuple[float, float]
    b: tuple[float, float]


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    polygon: tuple[tuple[float, float], ...]
    alarm_after_s: float | None = None


@dataclass(frozen=True)
class Config:
    camera_id: str
    source: str
    lines: tuple[LineSpec, ...] = ()
    zones: tuple[ZoneSpec, ...] = ()
    fps: float | None = None  # None: read from seqinfo.ini or the video stream
    model: str = "yolov8n.pt"
    tracker: str = "bytetrack.yaml"
    classes: tuple[str, ...] = ("person",)
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str | None = None
    anchor: str = "bottom_center"
    min_distance: float = 0.0  # hysteresis dead band in pixels
    min_frames: int = 1  # frames a side/zone change must hold
    max_age: int = 30  # frames before a lost track's state is dropped
    entry_requires_outside: bool = False  # zone_enter only for tracks first seen outside the zone
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def debounce(self) -> bool:
        return self.min_distance > 0 or self.min_frames > 1

    def with_overrides(self, **kwargs: Any) -> Config:
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})


def _pt(v: Any) -> tuple[float, float]:
    return (float(v[0]), float(v[1]))


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    debounce = raw.pop("debounce", {}) or {}
    lines = tuple(LineSpec(d["name"], _pt(d["a"]), _pt(d["b"])) for d in raw.pop("lines", []) or [])
    zones = tuple(
        ZoneSpec(d["name"], tuple(_pt(p) for p in d["polygon"]), d.get("alarm_after_s"))
        for d in raw.pop("zones", []) or []
    )
    known = {f for f in Config.__dataclass_fields__} - {"lines", "zones", "extra"}
    kwargs = {k: raw.pop(k) for k in list(raw) if k in known}
    kwargs["source"] = _expand_env(str(kwargs["source"]))
    if "classes" in kwargs:
        kwargs["classes"] = tuple(kwargs["classes"])
    if "device" in kwargs and kwargs["device"] is not None:
        kwargs["device"] = str(kwargs["device"])
    return Config(
        lines=lines,
        zones=zones,
        min_distance=float(debounce.get("min_distance", 0.0)),
        min_frames=int(debounce.get("min_frames", 1)),
        extra=raw,
        **kwargs,
    )
