"""SQLAlchemy database layer (supports PostgreSQL via DATABASE_URL or local SQLite fallback)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "dropout_guard.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB.as_posix()}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(String(64), nullable=False, index=True)
    department = Column(String(32), nullable=False)
    attendance_pct = Column(Float, nullable=False)
    midterm_pct = Column(Float, nullable=False)
    backlogs_count = Column(Integer, nullable=False)
    risk_probability = Column(Float, nullable=False)
    risk_tier = Column(String(20), nullable=False)
    top_drivers_json = Column(String(512), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


def init_db() -> None:
    DEFAULT_DB.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
