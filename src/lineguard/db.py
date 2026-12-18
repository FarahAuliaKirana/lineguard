"""Database schema (SQLAlchemy Core). Works on MySQL 8 and on SQLite for tests."""

from __future__ import annotations

import os

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
)
from sqlalchemy.engine import Engine

DEFAULT_DB_URL = "mysql+pymysql://lineguard:lineguard@127.0.0.1:3306/lineguard"

metadata = MetaData()

events = Table(
    "events",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("camera_id", String(64), nullable=False),
    Column("ts", DateTime(), nullable=False),
    Column("frame", Integer, nullable=False),
    Column("track_id", Integer, nullable=False),
    Column("cls", String(32), nullable=False),
    Column("event_type", String(16), nullable=False),  # cross_in/cross_out/zone_enter/zone_exit/zone_alarm
    Column("line_or_zone", String(64), nullable=False),
    Column("confidence", Float, nullable=True),
    Column("dwell_seconds", Float, nullable=True),
    Index("ix_events_camera_ts", "camera_id", "ts"),
)


def db_url_from_env() -> str:
    return os.environ.get("LINEGUARD_DB_URL", DEFAULT_DB_URL)


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or db_url_from_env(), pool_pre_ping=True, future=True)


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)
