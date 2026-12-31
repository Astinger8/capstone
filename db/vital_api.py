"""Receive processed radar packets and store them in the existing PostgreSQL tables."""

import logging
import os
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CAPSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(CAPSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(CAPSTONE_ROOT))

from breathing_report import DEMO_REPORT_DATE, json_number, load_daily_readings, report_payload
from care_report import load_care_report
from postgres_db import connect_db, psycopg
from room_layout_manager import (
    DEFAULT_LAYOUT_DIR,
    STUDIO_HTML_PATH,
    RoomLayoutStore,
    get_builtin_templates,
)
import sqlite_store
from summary_report import (
    DEFAULT_MIN_MEASURED_DAYS,
    ReportSource,
    load_saved_weekly_reports,
    load_summary_report,
    save_weekly_report,
)

KST = timezone(timedelta(hours=9))
Measurement = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
Coordinate = Annotated[Decimal, Field(allow_inf_nan=False)]
SampleCount = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Point3D = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
PacketIdentifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")]
MAX_REALTIME_SUBJECTS = 1000
DEFAULT_REALTIME_STALE_SEC = 30.0
_UI_STATUS_MAP: dict[str, Literal["normal", "warning", "emergency"]] = {
    "NORMAL": "normal",
    "WARNING": "warning",
    "EMERGENCY": "emergency",
}
_REALTIME_LOCK = Lock()
_REALTIME_STREAMS: dict[int, tuple[datetime, dict]] = {}
_REALTIME_SOURCE_STREAMS: dict[tuple[int, str], tuple[datetime, dict]] = {}
_FALL_RESET_SEQ: dict[int, int] = {}
_LAYOUT_SEQ: dict[int, int] = {}
MULTI_SOURCE_SYNC_WINDOW_SEC = 2.5
DASHBOARD_HTML = CAPSTONE_ROOT / "care_dashboard.html"
logger = logging.getLogger(__name__)


def _get_room_layout_store() -> RoomLayoutStore:
    custom_dir = os.getenv("VITAL_ROOM_LAYOUT_DIR", "").strip()
    return RoomLayoutStore(Path(custom_dir) if custom_dir else DEFAULT_LAYOUT_DIR)


def _use_sqlite_backend() -> bool:
    return os.getenv("VITAL_DB_BACKEND", "postgres").strip().lower() == "sqlite"


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("VITAL_CORS_ORIGINS", "*").strip()
    if not raw:
        return ["*"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


app = FastAPI(title="Capstone Vital API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_timestamp(value: datetime) -> datetime:
    # Prototype contract: the supplied timezone-free samples use Korean time.
    if value.tzinfo is None:
        value = value.replace(tzinfo=KST)
    return value.astimezone(timezone.utc)


def _to_ui_status(status: str) -> Literal["normal", "warning", "emergency", "unknown"]:
    return _UI_STATUS_MAP.get(status.strip().upper(), "unknown")


def clear_realtime_streams() -> None:
    with _REALTIME_LOCK:
        _REALTIME_STREAMS.clear()
        _REALTIME_SOURCE_STREAMS.clear()
        _FALL_RESET_SEQ.clear()
        _LAYOUT_SEQ.clear()


class Packet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_id: Annotated[int, Field(strict=True, gt=0)] | None = None
    source_id: PacketIdentifier | None = None
    message_id: PacketIdentifier | None = None
    timestamp: datetime
    status_level: Annotated[str, Field(min_length=1, max_length=32)]

    @model_validator(mode="after")
    def require_identifier_pair(self):
        if (self.source_id is None) != (self.message_id is None):
            raise ValueError("source_id and message_id must be provided together")
        return self

    @field_validator("timestamp", mode="before")
    @classmethod
    def require_datetime_text(cls, value):
        if not isinstance(value, (str, datetime)):
            raise ValueError("timestamp must be date/time text")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _normalize_timestamp(value)


class Location(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: Coordinate
    y: Coordinate
    z: Coordinate


class VitalEvent(Packet):
    packet_type: Literal["DETAILED_EVENT_LOG"]
    event_type: Annotated[str, Field(min_length=1, max_length=128)]
    duration_sec: Measurement | None = None
    breath_rate: Measurement | None = None
    heart_rate: Measurement | None = None
    # The producer has not specified the sign or unit of this metric yet.
    breath_deviation: Coordinate | None = None
    location: Location | None = None


class VitalSummary(Packet):
    packet_type: Literal["PERIODIC_SUMMARY_STATS"]
    period_seconds: Annotated[int, Field(strict=True, gt=0)]
    avg_breath_rate: Measurement | None = None
    min_breath_rate: Measurement | None = None
    max_breath_rate: Measurement | None = None
    valid_sample_count: SampleCount | None = None
    avg_heart_rate: Measurement | None = None
    active_time_sec: Measurement | None = None

    @model_validator(mode="after")
    def validate_summary(self):
        if self.active_time_sec is not None and self.active_time_sec > self.period_seconds:
            raise ValueError("active_time_sec must not exceed period_seconds")
        low, avg, high = self.min_breath_rate, self.avg_breath_rate, self.max_breath_rate
        if self.valid_sample_count == 0 and any(v is not None for v in (low, avg, high)):
            raise ValueError("breath rate stats must be null when valid_sample_count is 0")
        if low is not None and high is not None and low > high:
            raise ValueError("min_breath_rate must not exceed max_breath_rate")
        if avg is not None and low is not None and avg < low:
            raise ValueError("avg_breath_rate must not be below min_breath_rate")
        if avg is not None and high is not None and avg > high:
            raise ValueError("avg_breath_rate must not exceed max_breath_rate")
        return self


class StoredPacket(BaseModel):
    saved: bool = True
    record_id: int
    subject_id: int


class RealtimePosition(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: Annotated[int, Field(strict=True)] | Annotated[str, Field(min_length=1, max_length=64)] | None = None
    x: FiniteFloat
    y: FiniteFloat
    z: FiniteFloat
    speed: FiniteFloat | None = None
    range_bin: Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)] | None = None
    is_moving: bool | None = None


class RealtimeVital(BaseModel):
    model_config = ConfigDict(extra="ignore")

    breath_rate: NonNegativeFloat | None = None
    heart_rate: NonNegativeFloat | None = None
    breath_deviation: FiniteFloat | None = None
    br_fft: NonNegativeFloat | None = None
    br_peak: NonNegativeFloat | None = None
    br_ti_board: NonNegativeFloat | None = None


class RealtimeFall(BaseModel):
    model_config = ConfigDict(extra="ignore")

    state: Annotated[str, Field(min_length=1, max_length=32)] = "NORMAL"
    fall_type: Annotated[str, Field(min_length=1, max_length=32)] | None = None
    posture: Annotated[str, Field(min_length=1, max_length=32)] | None = None
    height_top_m: NonNegativeFloat | None = None
    centroid_z_m: FiniteFloat | None = None
    baseline_height_m: NonNegativeFloat | None = None
    height_drop_m: NonNegativeFloat | None = None
    vertical_speed_mps: NonNegativeFloat | None = None
    immobility_sec: NonNegativeFloat | None = None
    confidence: NonNegativeFloat | None = None
    reason: Annotated[str, Field(max_length=256)] | None = None


class RealtimeSensorMount(BaseModel):
    model_config = ConfigDict(extra="ignore")

    x: FiniteFloat = 0.0
    y: FiniteFloat = 0.0
    z: FiniteFloat = 1.0
    tilt_deg: FiniteFloat = 0.0
    yaw_deg: FiniteFloat = 0.0


class RealtimeSensorInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source_id: PacketIdentifier
    sensor_index: Annotated[int, Field(strict=True, ge=1, le=16)] = 1
    connected: bool = True
    raw_point_count: SampleCount = 0
    cluster_point_count: SampleCount = 0
    breath_rate: NonNegativeFloat | None = None
    breath_deviation: FiniteFloat | None = None
    fft_snr: NonNegativeFloat | None = None
    mount: RealtimeSensorMount | None = None


class RealtimeFusionInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: Literal["SINGLE", "DUAL_FUSED"] = "SINGLE"
    active_sensor_count: Annotated[int, Field(strict=True, ge=0, le=16)] = 1
    registered_sensor_count: Annotated[int, Field(strict=True, ge=1, le=16)] = 1
    primary_vital_source: PacketIdentifier | None = None
    overlap_voxel_count: SampleCount = 0
    blind_spot_recovered: bool = False
    sensors: Annotated[list[RealtimeSensorInfo], Field(max_length=16)] = Field(default_factory=list)


class RealtimeStreamPacket(BaseModel):
    model_config = ConfigDict(extra="ignore")

    packet_type: Literal["REALTIME_UI_STREAM"] = "REALTIME_UI_STREAM"
    subject_id: Annotated[int, Field(strict=True, gt=0)] | None = None
    source_id: PacketIdentifier | None = None
    timestamp: datetime
    status: Annotated[str, Field(min_length=1, max_length=32)]
    action: Annotated[str, Field(min_length=1, max_length=32)] | None = None
    position: RealtimePosition | None = None
    vital: RealtimeVital | None = None
    fall: RealtimeFall | None = None
    fusion: RealtimeFusionInfo | None = None
    valid_point_count: SampleCount | None = None
    point_cloud: Annotated[list[Point3D], Field(max_length=2048)] = Field(default_factory=list)
    point_cloud_tags: Annotated[list[Annotated[int, Field(strict=True, ge=1, le=16)]], Field(max_length=2048)] | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def require_datetime_text(cls, value):
        if not isinstance(value, (str, datetime)):
            raise ValueError("timestamp must be date/time text")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _normalize_timestamp(value)


class RealtimeStreamAck(BaseModel):
    received: bool = True
    subject_id: int
    received_at: datetime
    reset_seq: int = 0
    layout_seq: int = 0


def resolve_subject_id(subject_id: int | None) -> int:
    if subject_id is not None:
        return subject_id
    fallback = os.getenv("VITAL_DEFAULT_SUBJECT_ID", "")
    try:
        resolved = int(fallback)
        if resolved <= 0:
            raise ValueError
        return resolved
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Send subject_id or configure VITAL_DEFAULT_SUBJECT_ID for a single-subject demo.",
        ) from None


def resolve_subject(packet: Packet) -> int:
    return resolve_subject_id(packet.subject_id)


def insert_record(table: str, id_column: str, columns: str, parameters: tuple, packet: Packet) -> int:
    # Table and column names are fixed by the endpoints. Packet values are bound separately.
    values = parameters
    insert_columns = columns
    conflict = ""
    if packet.source_id is not None:
        insert_columns += ", source_id, message_id"
        values += (packet.source_id, packet.message_id)
        conflict = " ON CONFLICT (source_id, message_id) DO NOTHING"
    placeholders = ", ".join(["%s"] * len(values))
    query = (
        f"INSERT INTO {table} ({insert_columns}) VALUES ({placeholders})"
        f"{conflict} RETURNING {id_column}"
    )
    try:
        # Commit finishes before a success response is returned; exceptions roll back.
        with connect_db() as connection:
            if conflict:
                # A new statement can see a concurrent insert committed while ON CONFLICT waited.
                connection.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
            row = connection.execute(query, values).fetchone()
            if row is None and conflict:
                row = connection.execute(
                    f"SELECT {id_column}, {columns} FROM {table} WHERE source_id = %s AND message_id = %s",
                    (packet.source_id, packet.message_id),
                ).fetchone()
                if row is None:
                    raise HTTPException(status_code=503, detail="Existing record changed; retry the same packet.")
                if tuple(row[1:]) != parameters:
                    raise HTTPException(status_code=409, detail="This source_id and message_id already identify a different packet.")
            return row[0]
    except psycopg.errors.ForeignKeyViolation:
        raise HTTPException(status_code=422, detail="subject_id is not registered.") from None
    except psycopg.errors.CheckViolation:
        raise HTTPException(status_code=422, detail="Values violate a database constraint.") from None
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL write failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not store packet; check the database schema.") from None


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the integrated 3D Care Monitoring Dashboard directly from the API server."""
    if DASHBOARD_HTML.is_file():
        return FileResponse(DASHBOARD_HTML, media_type="text/html; charset=utf-8")
    return HTMLResponse("<h1>Capstone Vital API</h1><p>Open <a href='/docs'>/docs</a></p>")


@app.get("/studio", include_in_schema=False)
def serve_room_layout_studio():
    """Serve the interactive 2D/3D Custom Room Layout Studio directly from the unified server."""
    if STUDIO_HTML_PATH.is_file():
        return FileResponse(STUDIO_HTML_PATH, media_type="text/html; charset=utf-8")
    raise HTTPException(status_code=404, detail="room_layout_studio.html not found")


@app.get("/api/v1/room-templates")
def read_room_templates() -> dict[str, Any]:
    """Return built-in Korean elderly housing templates for quick onboarding."""
    return {"templates": get_builtin_templates()}


@app.get("/api/v1/room-layouts")
def read_room_layouts() -> dict[str, Any]:
    """List all saved per-household custom room layouts."""
    store = _get_room_layout_store()
    return {"layouts": store.list_layouts()}


@app.get("/api/v1/room-layouts/{layout_id}")
def read_room_layout(layout_id: str) -> dict[str, Any]:
    """Retrieve one household room layout by layout_id."""
    store = _get_room_layout_store()
    try:
        item = store.get_layout(layout_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if item is None:
        raise HTTPException(status_code=404, detail="Room layout not found.")
    return item


@app.get("/api/v1/subjects/{subject_id}/room-layout")
def read_subject_room_layout(subject_id: int) -> dict[str, Any]:
    """Retrieve the active custom room layout and FallConfig rest_zones for a subject_id."""
    if subject_id <= 0:
        raise HTTPException(status_code=422, detail="subject_id must be positive.")
    store = _get_room_layout_store()
    item = store.get_layout_by_subject(subject_id)
    if item is None:
        raise HTTPException(status_code=404, detail="No custom room layout saved for this subject.")
    return item


@app.put("/api/v1/room-layouts/{layout_id}")
def save_room_layout(layout_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Save a custom household room layout and bump layout_seq so live radars hot-reload rest_zones."""
    store = _get_room_layout_store()
    merged = dict(payload)
    merged["layout_id"] = layout_id
    try:
        saved = store.save_layout(merged)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    sid = int(saved["subject_id"])
    with _REALTIME_LOCK:
        _LAYOUT_SEQ[sid] = _LAYOUT_SEQ.get(sid, 0) + 1
    return saved


@app.delete("/api/v1/room-layouts/{layout_id}")
def delete_room_layout(layout_id: str) -> dict[str, Any]:
    """Delete a custom household room layout."""
    store = _get_room_layout_store()
    try:
        existing = store.get_layout(layout_id)
        deleted = store.delete_layout(layout_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if not deleted:
        raise HTTPException(status_code=404, detail="Room layout not found.")
    if existing is not None:
        sid = int(existing["subject_id"])
        with _REALTIME_LOCK:
            _LAYOUT_SEQ[sid] = _LAYOUT_SEQ.get(sid, 0) + 1
    return {"deleted": True, "layout_id": layout_id}


@app.get("/api/v1/health")
def health_check() -> dict:
    """Report server status, active DB backend, and live stream subjects."""
    backend = "sqlite" if _use_sqlite_backend() else "postgres"
    db_ok = False
    try:
        if backend == "sqlite":
            with sqlite_store.connect_sqlite() as conn:
                conn.execute("SELECT 1").fetchone()
            db_ok = True
        else:
            with connect_db() as conn:
                conn.execute("SELECT 1").fetchone()
            db_ok = True
    except Exception:
        db_ok = False

    with _REALTIME_LOCK:
        active_subjects = sorted(_REALTIME_STREAMS.keys())

    return {
        "status": "ok",
        "db_backend": backend,
        "db_ok": db_ok,
        "default_subject_id": os.getenv("VITAL_DEFAULT_SUBJECT_ID", "1"),
        "active_realtime_subjects": active_subjects,
        "dashboard_available": DASHBOARD_HTML.is_file(),
    }


@app.post("/api/v1/vital-events", status_code=201, response_model=StoredPacket,
          responses={409: {"description": "Message ID reused with different content"}})
def receive_event(packet: VitalEvent):
    subject_id = resolve_subject(packet)
    location = packet.location
    if _use_sqlite_backend():
        try:
            record_id = sqlite_store.insert_event(
                subject_id=subject_id,
                logged_at=packet.timestamp,
                status_level=packet.status_level,
                event_type=packet.event_type,
                duration_sec=packet.duration_sec,
                breath_rate=packet.breath_rate,
                heart_rate=packet.heart_rate,
                breath_deviation=packet.breath_deviation,
                location_x=location.x if location is not None else None,
                location_y=location.y if location is not None else None,
                location_z=location.z if location is not None else None,
                source_id=packet.source_id,
                message_id=packet.message_id,
            )
            return StoredPacket(record_id=record_id, subject_id=subject_id)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=422, detail="subject_id is not registered.") from None
        except sqlite_store.SQLiteConflictError:
            raise HTTPException(status_code=409, detail="This source_id and message_id already identify a different packet.") from None

    record_id = insert_record(
        "public.vital_event_logs", "log_id",
        "subject_id, logged_at, status_level, event_type, duration_sec, "
        "breath_rate, heart_rate, breath_deviation, location_x, location_y, location_z",
        (subject_id, packet.timestamp, packet.status_level, packet.event_type,
         packet.duration_sec, packet.breath_rate, packet.heart_rate,
         packet.breath_deviation,
         location.x if location is not None else None,
         location.y if location is not None else None,
         location.z if location is not None else None),
        packet,
    )
    return StoredPacket(record_id=record_id, subject_id=subject_id)


@app.post("/api/v1/vital-summary", status_code=201, response_model=StoredPacket,
          responses={409: {"description": "Message ID reused with different content"}})
def receive_summary(packet: VitalSummary):
    subject_id = resolve_subject(packet)
    if _use_sqlite_backend():
        try:
            record_id = sqlite_store.insert_summary(
                subject_id=subject_id,
                summary_at=packet.timestamp,
                status_level=packet.status_level,
                period_seconds=packet.period_seconds,
                avg_breath_rate=packet.avg_breath_rate,
                min_breath_rate=packet.min_breath_rate,
                max_breath_rate=packet.max_breath_rate,
                avg_heart_rate=packet.avg_heart_rate,
                active_time_sec=packet.active_time_sec,
                valid_sample_count=packet.valid_sample_count,
                source_id=packet.source_id,
                message_id=packet.message_id,
            )
            return StoredPacket(record_id=record_id, subject_id=subject_id)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=422, detail="subject_id is not registered.") from None
        except sqlite_store.SQLiteConflictError:
            raise HTTPException(status_code=409, detail="This source_id and message_id already identify a different packet.") from None

    record_id = insert_record(
        "public.vital_summaries", "summary_id",
        "subject_id, summary_at, status_level, period_seconds, avg_breath_rate, "
        "min_breath_rate, max_breath_rate, avg_heart_rate, active_time_sec, valid_sample_count",
        (subject_id, packet.timestamp, packet.status_level, packet.period_seconds,
         packet.avg_breath_rate, packet.min_breath_rate, packet.max_breath_rate,
         packet.avg_heart_rate, packet.active_time_sec, packet.valid_sample_count),
        packet,
    )
    return StoredPacket(record_id=record_id, subject_id=subject_id)


@app.get("/api/v1/recent-events", responses={404: {"description": "Subject not registered"}})
def read_recent_events(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> list[dict]:
    """Return latest stored warning/emergency events for real-time dashboard syncing."""
    if _use_sqlite_backend():
        try:
            return sqlite_store.list_recent_events(subject_id, limit=limit)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None
    try:
        with connect_db() as connection:
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            rows = connection.execute(
                """
                SELECT log_id, logged_at, status_level, event_type,
                       duration_sec, breath_rate, heart_rate,
                       location_x, location_y, location_z
                FROM public.vital_event_logs
                WHERE subject_id = %s
                ORDER BY logged_at DESC, log_id DESC
                LIMIT %s
                """,
                (subject_id, limit),
            ).fetchall()
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL recent events query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read recent events.") from None
    return [
        {
            "log_id": str(log_id),
            "logged_at": logged_at.astimezone(KST).isoformat(),
            "status_level": status_level,
            "event_type": event_type,
            "duration_sec": json_number(duration_sec),
            "breath_rate": json_number(breath_rate),
            "heart_rate": json_number(heart_rate),
            "location": (
                {"x": json_number(lx), "y": json_number(ly), "z": json_number(lz)}
                if lx is not None and ly is not None and lz is not None
                else None
            ),
        }
        for log_id, logged_at, status_level, event_type, duration_sec, breath_rate, heart_rate, lx, ly, lz in rows
    ]


def _merge_concurrent_source_frames(
    subject_id: int,
    received_at: datetime,
    active_entries: list[tuple[str, datetime, dict]],
) -> dict:
    """Server-side fusion when 2+ independent radar processes post distinct source_ids concurrently."""
    active_entries.sort(key=lambda item: item[0])
    latest_frame = max(active_entries, key=lambda item: item[1])[2]

    severity = {"EMERGENCY": 3, "WARNING": 2, "NORMAL": 1, "MEASURING": 0}
    fall_severity = {"FALL_CONFIRMED": 2, "FALL_SUSPECTED": 1, "NORMAL": 0}

    best_status = max((str(f.get("status", "MEASURING")).upper() for _, _, f in active_entries), key=lambda s: severity.get(s, 0))
    merged_pc: list[list[float]] = []
    merged_tags: list[int] = []
    pos_candidates: list[tuple[float, dict]] = []
    vital_candidates: list[tuple[float, str, dict]] = []
    fall_candidates: list[dict] = []
    sensor_infos: list[dict] = []

    for idx, (src_id, _, f) in enumerate(active_entries, start=1):
        pts = f.get("point_cloud") or []
        for pt in pts:
            if len(merged_pc) < 2048:
                merged_pc.append(pt)
                merged_tags.append(idx)
        pos = f.get("position")
        if isinstance(pos, dict) and pos.get("id") is not None:
            w = max(1.0, float(f.get("valid_point_count") or len(pts) or 1))
            pos_candidates.append((w, pos))
        vit = f.get("vital")
        br = float(vit.get("breath_rate") or 0.0) if isinstance(vit, dict) else 0.0
        dev = float(vit.get("breath_deviation") or 0.0) if isinstance(vit, dict) else 0.0
        if isinstance(vit, dict) and br > 0:
            vital_candidates.append((max(0.001, dev), src_id, vit))
        fl = f.get("fall")
        if isinstance(fl, dict):
            fall_candidates.append(fl)

        existing_mount = None
        if isinstance(f.get("fusion"), dict):
            s_list = f["fusion"].get("sensors") or []
            if s_list and isinstance(s_list[0], dict):
                existing_mount = s_list[0].get("mount")

        sensor_infos.append({
            "source_id": src_id,
            "sensor_index": idx,
            "connected": True,
            "raw_point_count": int(f.get("valid_point_count") or len(pts)),
            "cluster_point_count": len(pts),
            "breath_rate": br,
            "breath_deviation": dev,
            "fft_snr": 0.0,
            "mount": existing_mount,
        })

    if pos_candidates:
        tot_w = sum(w for w, _ in pos_candidates)
        best_pos_ref = max(pos_candidates, key=lambda item: item[0])[1]
        merged_pos = {
            **best_pos_ref,
            "x": round(sum(w * float(p["x"]) for w, p in pos_candidates) / tot_w, 2),
            "y": round(sum(w * float(p["y"]) for w, p in pos_candidates) / tot_w, 2),
            "z": round(sum(w * float(p["z"]) for w, p in pos_candidates) / tot_w, 2),
        }
    else:
        merged_pos = latest_frame.get("position")

    primary_vital_src = None
    if vital_candidates:
        vital_candidates.sort(key=lambda item: item[0], reverse=True)
        _, primary_vital_src, best_vital = vital_candidates[0]
        tot_vw = sum(w for w, _, _ in vital_candidates)
        merged_vital = {
            **best_vital,
            "breath_rate": round(sum(w * float(v["breath_rate"]) for w, _, v in vital_candidates) / tot_vw, 1),
        }
    else:
        merged_vital = latest_frame.get("vital")

    merged_fall = (
        max(fall_candidates, key=lambda fl: fall_severity.get(str(fl.get("state", "NORMAL")).upper(), 0))
        if fall_candidates
        else latest_frame.get("fall")
    )
    merged_action = (
        merged_fall.get("posture")
        if isinstance(merged_fall, dict) and merged_fall.get("state") in ("FALL_CONFIRMED", "FALL_SUSPECTED")
        else latest_frame.get("action")
    )
    blind_recovered = any(s["cluster_point_count"] < 2 for s in sensor_infos) and len(merged_pc) >= 3

    out = {
        **latest_frame,
        "subject_id": subject_id,
        "source_id": primary_vital_src or latest_frame.get("source_id"),
        "status": best_status,
        "ui_status": _to_ui_status(best_status),
        "action": merged_action,
        "position": merged_pos,
        "vital": merged_vital,
        "valid_point_count": len(merged_pc),
        "point_cloud": merged_pc,
        "point_cloud_tags": merged_tags,
        "fusion": {
            "mode": "DUAL_FUSED",
            "active_sensor_count": len(active_entries),
            "registered_sensor_count": len(active_entries),
            "primary_vital_source": primary_vital_src,
            "overlap_voxel_count": 0,
            "blind_spot_recovered": blind_recovered,
            "sensors": sensor_infos,
        },
    }
    if merged_fall is not None:
        out["fall"] = merged_fall
    return out


@app.post("/api/v1/realtime-stream", status_code=200, response_model=RealtimeStreamAck)
def receive_realtime_stream(packet: RealtimeStreamPacket):
    """Store only the latest realtime radar frame in memory (never written to PostgreSQL)."""
    subject_id = resolve_subject_id(packet.subject_id)
    received_at = _utc_now()
    frame = {
        "packet_type": packet.packet_type,
        "subject_id": subject_id,
        "source_id": packet.source_id,
        "timestamp": packet.timestamp.isoformat(),
        "status": packet.status,
        "ui_status": _to_ui_status(packet.status),
        "action": packet.action,
        "position": packet.position.model_dump() if packet.position is not None else None,
        "vital": packet.vital.model_dump() if packet.vital is not None else None,
        "valid_point_count": packet.valid_point_count,
        "point_cloud": [list(pt) for pt in packet.point_cloud],
    }
    if packet.fall is not None:
        frame["fall"] = packet.fall.model_dump()
    if packet.fusion is not None:
        frame["fusion"] = packet.fusion.model_dump()
    if packet.point_cloud_tags is not None:
        frame["point_cloud_tags"] = list(packet.point_cloud_tags)

    with _REALTIME_LOCK:
        if subject_id not in _REALTIME_STREAMS and len(_REALTIME_STREAMS) >= MAX_REALTIME_SUBJECTS:
            oldest_subject_id = min(_REALTIME_STREAMS, key=lambda key: _REALTIME_STREAMS[key][0])
            del _REALTIME_STREAMS[oldest_subject_id]

        is_prefused_dual = packet.fusion is not None and packet.fusion.mode == "DUAL_FUSED"
        if packet.source_id is not None and not is_prefused_dual:
            _REALTIME_SOURCE_STREAMS[(subject_id, packet.source_id)] = (received_at, frame)
            # Prune stale per-source entries for this subject
            concurrent: list[tuple[str, datetime, dict]] = []
            stale_keys: list[tuple[int, str]] = []
            for (sid, src), (ts_src, f_src) in _REALTIME_SOURCE_STREAMS.items():
                if sid != subject_id:
                    continue
                if abs((received_at - ts_src).total_seconds()) <= MULTI_SOURCE_SYNC_WINDOW_SEC:
                    concurrent.append((src, ts_src, f_src))
                elif (received_at - ts_src).total_seconds() > DEFAULT_REALTIME_STALE_SEC:
                    stale_keys.append((sid, src))
            for k in stale_keys:
                del _REALTIME_SOURCE_STREAMS[k]

            if len(concurrent) >= 2:
                frame = _merge_concurrent_source_frames(subject_id, received_at, concurrent)

        _REALTIME_STREAMS[subject_id] = (received_at, frame)
        reset_seq = _FALL_RESET_SEQ.get(subject_id, 0)
        layout_seq = _LAYOUT_SEQ.get(subject_id, 0)
    return RealtimeStreamAck(
        received=True,
        subject_id=subject_id,
        received_at=received_at,
        reset_seq=reset_seq,
        layout_seq=layout_seq,
    )


@app.post("/api/v1/fall-reset")
def reset_fall_state(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
) -> dict:
    """Acknowledge and clear a latched fall emergency for a subject."""
    with _REALTIME_LOCK:
        seq = _FALL_RESET_SEQ.get(subject_id, 0) + 1
        _FALL_RESET_SEQ[subject_id] = seq
        if subject_id in _REALTIME_STREAMS:
            ts_prev, frame_prev = _REALTIME_STREAMS[subject_id]
            updated = dict(frame_prev)
            updated["status"] = "NORMAL"
            updated["ui_status"] = "normal"
            if updated.get("action") == "FALLEN":
                updated["action"] = "STANDING"
            if "fall" in updated and isinstance(updated["fall"], dict):
                updated["fall"] = {**updated["fall"], "state": "NORMAL", "posture": "STANDING", "reason": "관리자 응급 확인 해제"}
            _REALTIME_STREAMS[subject_id] = (ts_prev, updated)
        for (sid, src), (ts_s, f_s) in list(_REALTIME_SOURCE_STREAMS.items()):
            if sid == subject_id:
                upd_s = dict(f_s)
                upd_s["status"] = "NORMAL"
                upd_s["ui_status"] = "normal"
                if upd_s.get("action") == "FALLEN":
                    upd_s["action"] = "STANDING"
                if "fall" in upd_s and isinstance(upd_s["fall"], dict):
                    upd_s["fall"] = {**upd_s["fall"], "state": "NORMAL", "posture": "STANDING", "reason": "관리자 응급 확인 해제"}
                _REALTIME_SOURCE_STREAMS[(sid, src)] = (ts_s, upd_s)
    return {"reset": True, "subject_id": subject_id, "reset_seq": seq}


@app.get("/api/v1/realtime-stream")
def read_realtime_stream(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    stale_after_sec: Annotated[float, Query(gt=0, le=3600)] = DEFAULT_REALTIME_STALE_SEC,
) -> dict:
    """Return the latest in-memory realtime radar frame and freshness status for a subject."""
    with _REALTIME_LOCK:
        entry = _REALTIME_STREAMS.get(subject_id)
    if entry is None:
        return {
            "subject_id": subject_id,
            "connected": False,
            "stale": False,
            "age_sec": None,
            "received_at": None,
            "frame": None,
        }
    received_at, frame = entry
    age_sec = max(0.0, (_utc_now() - received_at).total_seconds())
    stale = age_sec > stale_after_sec
    return {
        "subject_id": subject_id,
        "connected": not stale,
        "stale": stale,
        "age_sec": round(age_sec, 3),
        "received_at": received_at.isoformat(),
        "frame": frame,
    }


@app.get(
    "/api/v1/breathing-report",
    responses={404: {"description": "Subject not registered"}},
)
def read_breathing_report(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    report_date: Annotated[date, Query(ge=date.min + timedelta(days=14))] = DEMO_REPORT_DATE,
) -> dict:
    """Compare the 14 completed Korean dates before report_date using noon demo readings."""
    if _use_sqlite_backend():
        try:
            return sqlite_store.load_breathing_report_sqlite(subject_id, report_date)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None
    try:
        with connect_db() as connection:
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            days = load_daily_readings(connection, subject_id, report_date)
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL report query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read the breathing report.") from None

    return report_payload(subject_id, report_date, days)


@app.get("/api/v1/care-subjects")
def read_care_subjects() -> list[dict[str, str]]:
    """List subjects registered in the local demo database."""
    if _use_sqlite_backend():
        return sqlite_store.list_subjects()
    try:
        with connect_db() as connection:
            rows = connection.execute(
                "SELECT subject_id, display_name FROM public.subjects ORDER BY subject_id"
            ).fetchall()
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL subject query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read subjects.") from None
    return [{"subject_id": str(subject_id), "display_name": display_name} for subject_id, display_name in rows]


@app.get("/api/v1/care-report", responses={404: {"description": "Subject not registered"}})
def read_care_report(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)],
    report_date: Annotated[date, Query(ge=date.min + timedelta(days=14))] = DEMO_REPORT_DATE,
) -> dict:
    """Compare two weeks in Korean time and return the latest 50 received event logs."""
    if report_date.weekday() != 0:
        raise HTTPException(status_code=422, detail="report_date must be a Monday in Korean time.")
    if _use_sqlite_backend():
        try:
            return sqlite_store.load_care_report_sqlite(subject_id, report_date)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None
    try:
        with connect_db() as connection:
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            return load_care_report(connection, subject_id, report_date)
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL care report query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read the care report.") from None


@app.get("/api/v1/summary-report", responses={404: {"description": "Subject not registered"}})
def read_summary_report(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    report_date: Annotated[date, Query(ge=date.min + timedelta(days=14))] = DEMO_REPORT_DATE,
    source: ReportSource = "auto",
    min_measured_days: Annotated[int, Query(ge=1, le=7)] = DEFAULT_MIN_MEASURED_DAYS,
) -> dict:
    """Compare 14 completed KST days using vital_summaries (weighted by valid_sample_count) and archived daily_summaries."""
    if _use_sqlite_backend():
        try:
            return sqlite_store.load_summary_report_sqlite(
                subject_id,
                report_date,
                source=source,
                min_measured_days=min_measured_days,
            )
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None
    try:
        with connect_db() as connection:
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            return load_summary_report(
                connection,
                subject_id,
                report_date,
                source=source,
                min_measured_days=min_measured_days,
            )
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL summary report query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read the summary report.") from None


@app.post("/api/v1/weekly-reports/generate", status_code=201, responses={404: {"description": "Subject not registered"}})
def generate_and_save_weekly_report(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    report_date: Annotated[date | None, Query()] = None,
    source: ReportSource = "auto",
    min_measured_days: Annotated[int, Query(ge=1, le=7)] = DEFAULT_MIN_MEASURED_DAYS,
) -> dict:
    """Generate and persist a 14-day weighted weekly health report into weekly_reports (365-day archive)."""
    target_date = report_date or (_utc_now().astimezone(KST).date() + timedelta(days=1))
    if target_date < date.min + timedelta(days=14):
        raise HTTPException(status_code=422, detail="report_date is out of range.")

    if _use_sqlite_backend():
        try:
            report_id, rep = sqlite_store.save_weekly_report_sqlite(
                subject_id,
                target_date,
                source=source,
                min_measured_days=min_measured_days,
            )
            return {
                "saved": True,
                "report_id": str(report_id),
                "subject_id": subject_id,
                "report_date": target_date.isoformat(),
                "report": rep,
            }
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None

    try:
        with connect_db() as connection:
            connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            rep = load_summary_report(
                connection,
                subject_id,
                target_date,
                source=source,
                min_measured_days=min_measured_days,
            )
            report_id = save_weekly_report(connection, rep)
            return {
                "saved": True,
                "report_id": str(report_id),
                "subject_id": subject_id,
                "report_date": target_date.isoformat(),
                "report": rep,
            }
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL weekly report save failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not generate weekly report.") from None


@app.get("/api/v1/weekly-reports", responses={404: {"description": "Subject not registered"}})
def read_weekly_reports(
    subject_id: Annotated[int, Query(gt=0, le=2**63 - 1)] = 1,
    limit: Annotated[int, Query(ge=1, le=52)] = 12,
) -> list[dict]:
    """List persisted weekly health reports (365-day retention) for a subject."""
    if _use_sqlite_backend():
        try:
            return sqlite_store.load_weekly_reports_sqlite(subject_id, limit=limit)
        except sqlite_store.SQLiteSubjectNotFoundError:
            raise HTTPException(status_code=404, detail="subject_id is not registered.") from None
    try:
        with connect_db() as connection:
            subject = connection.execute(
                "SELECT 1 FROM public.subjects WHERE subject_id = %s", (subject_id,)
            ).fetchone()
            if subject is None:
                raise HTTPException(status_code=404, detail="subject_id is not registered.")
            return load_saved_weekly_reports(connection, subject_id, limit=limit)
    except (psycopg.OperationalError, psycopg.InterfaceError):
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable; check server settings.") from None
    except psycopg.Error as exc:
        logger.error("PostgreSQL weekly reports query failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not read weekly reports.") from None
