"""Zero-config SQLite persistence backend matching the PostgreSQL Vital API contract.

Activated only when VITAL_DB_BACKEND=sqlite (default remains PostgreSQL so all
PostgreSQL workflows and tests behave identically).
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

from breathing_report import DailyReading, json_number, report_payload
from summary_report import (
    DEFAULT_CALC_VERSION,
    DEFAULT_MIN_MEASURED_DAYS,
    DailySummaryRow,
    ReportSource,
    build_summary_report,
)

KST = timezone(timedelta(hours=9))
DAY_SECONDS = 86400
REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_JSON = Path(__file__).resolve().parent / "demo" / "care_monitor_subjects.json"


class SQLiteSubjectNotFoundError(Exception):
    """Raised when subject_id is not registered in SQLite."""


class SQLiteConflictError(Exception):
    """Raised when (source_id, message_id) is reused with a different payload."""


def get_sqlite_path() -> Path:
    raw = os.getenv("VITAL_SQLITE_PATH", "").strip()
    if raw:
        return Path(raw)
    return REPO_ROOT / "data" / "capstone_local.db"


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS subjects (
    subject_id INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS observations (
    observation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    observed_at TEXT NOT NULL,
    breathing_rate_bpm TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS vital_event_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    logged_at TEXT NOT NULL,
    status_level TEXT NOT NULL,
    event_type TEXT NOT NULL,
    duration_sec TEXT,
    breath_rate TEXT,
    heart_rate TEXT,
    breath_deviation TEXT,
    location_x TEXT,
    location_y TEXT,
    location_z TEXT,
    source_id TEXT,
    message_id TEXT,
    received_at TEXT NOT NULL,
    CHECK ((source_id IS NULL) = (message_id IS NULL)),
    UNIQUE (source_id, message_id)
);

CREATE TABLE IF NOT EXISTS vital_summaries (
    summary_id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    summary_at TEXT NOT NULL,
    status_level TEXT NOT NULL,
    period_seconds INTEGER NOT NULL,
    avg_breath_rate TEXT,
    min_breath_rate TEXT,
    max_breath_rate TEXT,
    avg_heart_rate TEXT,
    active_time_sec TEXT,
    valid_sample_count INTEGER,
    source_id TEXT,
    message_id TEXT,
    received_at TEXT NOT NULL,
    CHECK ((source_id IS NULL) = (message_id IS NULL)),
    UNIQUE (source_id, message_id)
);

CREATE TABLE IF NOT EXISTS weekly_reports (
    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id INTEGER NOT NULL REFERENCES subjects(subject_id),
    report_date TEXT NOT NULL,
    calc_version TEXT NOT NULL DEFAULT 'v1',
    comparison_status TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    report_payload TEXT NOT NULL,
    UNIQUE (subject_id, report_date, calc_version)
);

CREATE INDEX IF NOT EXISTS idx_sqlite_events_subject_logged
    ON vital_event_logs (subject_id, logged_at DESC, log_id DESC);

CREATE INDEX IF NOT EXISTS idx_sqlite_summaries_subject_at
    ON vital_summaries (subject_id, summary_at);

CREATE INDEX IF NOT EXISTS idx_sqlite_observations_subject_at
    ON observations (subject_id, observed_at);
"""


def _dec_str(val: Decimal | None) -> str | None:
    if val is None:
        return None
    return format(val.normalize(), "f") if val != 0 else "0"


def _to_decimal(val: str | None) -> Decimal | None:
    if val is None or val == "":
        return None
    return Decimal(val)


def _utc_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=KST)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _seed_initial_data(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) FROM subjects").fetchone()[0]
    if count > 0:
        return

    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO subjects (display_name) VALUES (?)", ("[시연] 기본 대상자",))

    # Seed the 4 demo subjects from db/demo/care_monitor_subjects.json when present
    if DEMO_JSON.is_file():
        try:
            demo = json.loads(DEMO_JSON.read_text(encoding="utf-8"))
            for subject in demo.get("subjects", []):
                cur = conn.execute(
                    "INSERT INTO subjects (display_name) VALUES (?)",
                    (subject["display_name"],),
                )
                sid = cur.lastrowid
                source = f"capstone-care-demo-v1.{subject['key']}"
                for day in subject.get("daily", []):
                    d = date.fromisoformat(day["date"])
                    stamp = datetime.combine(d, time(12), tzinfo=KST).astimezone(timezone.utc).isoformat()
                    br = day.get("breathing_rate_bpm")
                    act = day.get("active_time_sec")
                    if br is not None:
                        conn.execute(
                            "INSERT INTO observations (subject_id, observed_at, breathing_rate_bpm) VALUES (?, ?, ?)",
                            (sid, stamp, _dec_str(Decimal(str(br)))),
                        )
                    if act is not None or br is not None:
                        br_dec = Decimal(str(br)) if br is not None else None
                        conn.execute(
                            """
                            INSERT INTO vital_summaries (
                                subject_id, summary_at, status_level, period_seconds,
                                avg_breath_rate, min_breath_rate, max_breath_rate,
                                avg_heart_rate, active_time_sec, valid_sample_count,
                                source_id, message_id, received_at
                            ) VALUES (?, ?, 'NORMAL', ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?)
                            """,
                            (
                                sid,
                                stamp,
                                DAY_SECONDS,
                                _dec_str(br_dec),
                                _dec_str(br_dec - Decimal("1.5")) if br_dec is not None else None,
                                _dec_str(br_dec + Decimal("1.5")) if br_dec is not None else None,
                                _dec_str(Decimal(str(act))) if act is not None else None,
                                600 if br_dec is not None else 0,
                                source,
                                day["date"],
                                now_iso,
                            ),
                        )
                for idx, ev in enumerate(subject.get("events", []), start=1):
                    ev_dt = _parse_iso(ev["timestamp"]).astimezone(timezone.utc).isoformat()
                    dur = ev.get("duration_sec")
                    conn.execute(
                        """
                        INSERT INTO vital_event_logs (
                            subject_id, logged_at, status_level, event_type,
                            duration_sec, breath_rate, heart_rate, breath_deviation,
                            location_x, location_y, location_z, source_id, message_id, received_at
                        ) VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, ?)
                        """,
                        (
                            sid,
                            ev_dt,
                            ev["status_level"],
                            ev["event_type"],
                            _dec_str(Decimal(str(dur))) if dur is not None else None,
                            source,
                            f"event-{idx}",
                            now_iso,
                        ),
                    )
        except Exception:
            # Keep at least subject 1 if demo JSON cannot be loaded.
            pass


@contextlib.contextmanager
def connect_sqlite() -> Iterator[sqlite3.Connection]:
    db_path = get_sqlite_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(SCHEMA_SQL)
        _seed_initial_data(conn)
        conn.commit()
        yield conn
    finally:
        conn.close()


def _check_subject_exists(conn: sqlite3.Connection, subject_id: int) -> None:
    row = conn.execute("SELECT 1 FROM subjects WHERE subject_id = ?", (subject_id,)).fetchone()
    if row is None:
        raise SQLiteSubjectNotFoundError(f"subject_id {subject_id} not registered")


def insert_event(
    *,
    subject_id: int,
    logged_at: datetime,
    status_level: str,
    event_type: str,
    duration_sec: Decimal | None,
    breath_rate: Decimal | None,
    heart_rate: Decimal | None,
    breath_deviation: Decimal | None,
    location_x: Decimal | None,
    location_y: Decimal | None,
    location_z: Decimal | None,
    source_id: str | None,
    message_id: str | None,
) -> int:
    payload = (
        subject_id,
        _utc_iso(logged_at),
        status_level,
        event_type,
        _dec_str(duration_sec),
        _dec_str(breath_rate),
        _dec_str(heart_rate),
        _dec_str(breath_deviation),
        _dec_str(location_x),
        _dec_str(location_y),
        _dec_str(location_z),
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        if source_id is not None and message_id is not None:
            existing = conn.execute(
                """
                SELECT log_id, subject_id, logged_at, status_level, event_type,
                       duration_sec, breath_rate, heart_rate, breath_deviation,
                       location_x, location_y, location_z
                FROM vital_event_logs
                WHERE source_id = ? AND message_id = ?
                """,
                (source_id, message_id),
            ).fetchone()
            if existing is not None:
                if tuple(existing[1:]) != payload:
                    raise SQLiteConflictError("Reused source_id/message_id with different event payload")
                return int(existing[0])

        cur = conn.execute(
            """
            INSERT INTO vital_event_logs (
                subject_id, logged_at, status_level, event_type,
                duration_sec, breath_rate, heart_rate, breath_deviation,
                location_x, location_y, location_z, source_id, message_id, received_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (*payload, source_id, message_id, now_iso),
        )
        conn.commit()
        return int(cur.lastrowid)


def insert_summary(
    *,
    subject_id: int,
    summary_at: datetime,
    status_level: str,
    period_seconds: int,
    avg_breath_rate: Decimal | None,
    min_breath_rate: Decimal | None,
    max_breath_rate: Decimal | None,
    avg_heart_rate: Decimal | None,
    active_time_sec: Decimal | None,
    valid_sample_count: int | None,
    source_id: str | None,
    message_id: str | None,
) -> int:
    payload = (
        subject_id,
        _utc_iso(summary_at),
        status_level,
        period_seconds,
        _dec_str(avg_breath_rate),
        _dec_str(min_breath_rate),
        _dec_str(max_breath_rate),
        _dec_str(avg_heart_rate),
        _dec_str(active_time_sec),
        valid_sample_count,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        if source_id is not None and message_id is not None:
            existing = conn.execute(
                """
                SELECT summary_id, subject_id, summary_at, status_level, period_seconds,
                       avg_breath_rate, min_breath_rate, max_breath_rate,
                       avg_heart_rate, active_time_sec, valid_sample_count
                FROM vital_summaries
                WHERE source_id = ? AND message_id = ?
                """,
                (source_id, message_id),
            ).fetchone()
            if existing is not None:
                if tuple(existing[1:]) != payload:
                    raise SQLiteConflictError("Reused source_id/message_id with different summary payload")
                return int(existing[0])

        cur = conn.execute(
            """
            INSERT INTO vital_summaries (
                subject_id, summary_at, status_level, period_seconds,
                avg_breath_rate, min_breath_rate, max_breath_rate,
                avg_heart_rate, active_time_sec, valid_sample_count,
                source_id, message_id, received_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (*payload, source_id, message_id, now_iso),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_subjects() -> list[dict[str, str]]:
    with connect_sqlite() as conn:
        rows = conn.execute("SELECT subject_id, display_name FROM subjects ORDER BY subject_id").fetchall()
    return [{"subject_id": str(sid), "display_name": name} for sid, name in rows]


def list_recent_events(subject_id: int, limit: int = 50) -> list[dict[str, Any]]:
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        rows = conn.execute(
            """
            SELECT log_id, logged_at, status_level, event_type,
                   duration_sec, breath_rate, heart_rate,
                   location_x, location_y, location_z
            FROM vital_event_logs
            WHERE subject_id = ?
            ORDER BY logged_at DESC, log_id DESC
            LIMIT ?
            """,
            (subject_id, limit),
        ).fetchall()
    return [
        {
            "log_id": str(log_id),
            "logged_at": _parse_iso(logged_at).astimezone(KST).isoformat(),
            "status_level": status_level,
            "event_type": event_type,
            "duration_sec": json_number(_to_decimal(duration_sec)),
            "breath_rate": json_number(_to_decimal(breath_rate)),
            "heart_rate": json_number(_to_decimal(heart_rate)),
            "location": (
                {
                    "x": json_number(_to_decimal(lx)),
                    "y": json_number(_to_decimal(ly)),
                    "z": json_number(_to_decimal(lz)),
                }
                if lx is not None and ly is not None and lz is not None
                else None
            ),
        }
        for log_id, logged_at, status_level, event_type, duration_sec, breath_rate, heart_rate, lx, ly, lz in rows
    ]


def _load_daily_readings_sqlite(conn: sqlite3.Connection, subject_id: int, report_date: date) -> list[DailyReading]:
    days = [report_date - timedelta(days=i) for i in range(14, 0, -1)]
    by_day: dict[date, list[Decimal | None]] = {d: [] for d in days}
    rows = conn.execute(
        "SELECT observed_at, breathing_rate_bpm FROM observations WHERE subject_id = ?",
        (subject_id,),
    ).fetchall()
    for observed_at, br_str in rows:
        dt_kst = _parse_iso(observed_at).astimezone(KST)
        if dt_kst.date() in by_day and dt_kst.hour == 12 and dt_kst.minute == 0:
            by_day[dt_kst.date()].append(_to_decimal(br_str))

    result: list[DailyReading] = []
    for d in days:
        vals = by_day[d]
        valid = [v for v in vals if v is not None]
        result.append(
            DailyReading(
                day=d,
                record_count=len(vals),
                valid_count=len(valid),
                rate_sum=sum(valid, Decimal(0)) if valid else None,
            )
        )
    return result


def load_breathing_report_sqlite(subject_id: int, report_date: date) -> dict:
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        days = _load_daily_readings_sqlite(conn, subject_id, report_date)
    return report_payload(subject_id, report_date, days)


def load_care_report_sqlite(subject_id: int, report_date: date) -> dict:
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        report = report_payload(
            subject_id,
            report_date,
            _load_daily_readings_sqlite(conn, subject_id, report_date),
        )
        start_day = report_date - timedelta(days=14)
        split_day = report_date - timedelta(days=7)

        weeks = {False: report["previous_week"], True: report["recent_week"]}
        act_days: dict[bool, set[date]] = {False: set(), True: set()}
        act_sum: dict[bool, Decimal] = {False: Decimal(0), True: Decimal(0)}
        for week in weeks.values():
            week.update(
                activity_days=0,
                total_activity_seconds=None,
                average_daily_activity_seconds=None,
                warning_log_count=0,
                emergency_log_count=0,
                warning_logs_by_time={"dawn": 0, "day": 0, "night": 0},
            )

        for summary_at, act_str in conn.execute(
            "SELECT summary_at, active_time_sec FROM vital_summaries WHERE subject_id = ? AND active_time_sec IS NOT NULL",
            (subject_id,),
        ).fetchall():
            d_kst = _parse_iso(summary_at).astimezone(KST).date()
            if start_day <= d_kst < report_date:
                is_recent = d_kst >= split_day
                act_days[is_recent].add(d_kst)
                act_sum[is_recent] += _to_decimal(act_str) or Decimal(0)

        for is_recent in (False, True):
            if act_days[is_recent]:
                cnt = len(act_days[is_recent])
                weeks[is_recent]["activity_days"] = cnt
                weeks[is_recent]["total_activity_seconds"] = json_number(act_sum[is_recent])
                weeks[is_recent]["average_daily_activity_seconds"] = json_number(act_sum[is_recent] / cnt)

        for logged_at, status_level in conn.execute(
            "SELECT logged_at, status_level FROM vital_event_logs WHERE subject_id = ?",
            (subject_id,),
        ).fetchall():
            dt_kst = _parse_iso(logged_at).astimezone(KST)
            if start_day <= dt_kst.date() < report_date:
                lvl = status_level.strip().upper()
                is_recent = dt_kst.date() >= split_day
                if lvl == "WARNING":
                    bucket = "dawn" if dt_kst.hour < 6 else "day" if dt_kst.hour < 18 else "night"
                    weeks[is_recent]["warning_log_count"] += 1
                    weeks[is_recent]["warning_logs_by_time"][bucket] += 1
                elif lvl == "EMERGENCY":
                    weeks[is_recent]["emergency_log_count"] += 1

        report["event_logs"] = [
            {
                "log_id": str(log_id),
                "logged_at": _parse_iso(logged_at).astimezone(KST).isoformat(),
                "status_level": status_level,
                "event_type": event_type,
                "duration_sec": json_number(_to_decimal(duration_sec)),
                "breath_rate": json_number(_to_decimal(breath_rate)),
            }
            for log_id, logged_at, status_level, event_type, duration_sec, breath_rate in conn.execute(
                """
                SELECT log_id, logged_at, status_level, event_type, duration_sec, breath_rate
                FROM vital_event_logs
                WHERE subject_id = ?
                ORDER BY logged_at DESC, log_id DESC
                LIMIT 50
                """,
                (subject_id,),
            ).fetchall()
        ]
        return report


def load_summary_report_sqlite(
    subject_id: int,
    report_date: date,
    *,
    source: ReportSource = "auto",
    calc_version: str = DEFAULT_CALC_VERSION,
    min_measured_days: int = DEFAULT_MIN_MEASURED_DAYS,
) -> dict:
    days_list = [report_date - timedelta(days=i) for i in range(14, 0, -1)]
    day_set = set(days_list)

    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        sum_rows = conn.execute(
            """
            SELECT summary_at, period_seconds, avg_breath_rate, min_breath_rate,
                   max_breath_rate, active_time_sec, valid_sample_count
            FROM vital_summaries
            WHERE subject_id = ?
            """,
            (subject_id,),
        ).fetchall()
        ev_rows = conn.execute(
            """
            SELECT logged_at, status_level
            FROM vital_event_logs
            WHERE subject_id = ?
            """,
            (subject_id,),
        ).fetchall()

    buckets: dict[date, dict[str, Any]] = {
        d: {
            "summary_count": 0,
            "measured_seconds": 0,
            "valid_sample_count": 0,
            "sample_rows": 0,
            "period_rows": 0,
            "weighted_sum": Decimal(0),
            "weight": Decimal(0),
            "mins": [],
            "maxs": [],
            "activities": [],
            "warn": 0,
            "emerg": 0,
            "dawn": 0,
            "day": 0,
            "night": 0,
        }
        for d in days_list
    }

    for summary_at, period_sec, avg_s, min_s, max_s, act_s, valid_cnt in sum_rows:
        d_kst = _parse_iso(summary_at).astimezone(KST).date()
        if d_kst not in day_set:
            continue
        b = buckets[d_kst]
        b["summary_count"] += 1
        avg_d = _to_decimal(avg_s)
        min_d = _to_decimal(min_s)
        max_d = _to_decimal(max_s)
        act_d = _to_decimal(act_s)
        if avg_d is not None:
            b["measured_seconds"] = min(DAY_SECONDS, b["measured_seconds"] + int(period_sec))
            if valid_cnt is not None and valid_cnt > 0:
                w = Decimal(valid_cnt)
                b["valid_sample_count"] += int(valid_cnt)
                b["sample_rows"] += 1
            else:
                w = Decimal(period_sec)
                b["period_rows"] += 1
            b["weighted_sum"] += avg_d * w
            b["weight"] += w
        if min_d is not None or avg_d is not None:
            b["mins"].append(min_d if min_d is not None else avg_d)
        if max_d is not None or avg_d is not None:
            b["maxs"].append(max_d if max_d is not None else avg_d)
        if act_d is not None:
            b["activities"].append(act_d)

    for logged_at, status_level in ev_rows:
        dt_kst = _parse_iso(logged_at).astimezone(KST)
        if dt_kst.date() not in day_set:
            continue
        b = buckets[dt_kst.date()]
        lvl = status_level.strip().upper()
        if lvl == "WARNING":
            b["warn"] += 1
            if dt_kst.hour < 6:
                b["dawn"] += 1
            elif dt_kst.hour < 18:
                b["day"] += 1
            else:
                b["night"] += 1
        elif lvl == "EMERGENCY":
            b["emerg"] += 1

    daily_rows: list[DailySummaryRow] = []
    for d in days_list:
        b = buckets[d]
        if b["sample_rows"] > 0 and b["period_rows"] > 0:
            method = "mixed"
        elif b["sample_rows"] > 0:
            method = "valid_sample_count"
        elif b["period_rows"] > 0:
            method = "period_seconds"
        else:
            method = "none"
        has_any = b["summary_count"] > 0 or b["warn"] > 0 or b["emerg"] > 0
        daily_rows.append(
            DailySummaryRow(
                summary_date=d,
                summary_count=b["summary_count"],
                measured_seconds=b["measured_seconds"],
                unmeasured_seconds=max(0, DAY_SECONDS - b["measured_seconds"]),
                valid_sample_count=b["valid_sample_count"],
                breath_rate_weighted_sum=b["weighted_sum"] if b["weight"] > 0 else None,
                breath_rate_weight=b["weight"],
                weighting_method=method,
                min_breath_rate=min(b["mins"]) if b["mins"] else None,
                max_breath_rate=max(b["maxs"]) if b["maxs"] else None,
                active_time_sec=sum(b["activities"], Decimal(0)) if b["activities"] else None,
                warning_log_count=b["warn"],
                emergency_log_count=b["emerg"],
                warning_dawn_count=b["dawn"],
                warning_day_count=b["day"],
                warning_night_count=b["night"],
                row_source="live" if has_any else "none",
            )
        )

    return build_summary_report(
        subject_id,
        report_date,
        daily_rows,
        source=source,
        calc_version=calc_version,
        min_measured_days=min_measured_days,
    )


def save_weekly_report_sqlite(
    subject_id: int,
    report_date: date,
    *,
    source: ReportSource = "auto",
    calc_version: str = DEFAULT_CALC_VERSION,
    min_measured_days: int = DEFAULT_MIN_MEASURED_DAYS,
) -> tuple[int, dict]:
    """Generate and UPSERT a 14-day weekly report into SQLite weekly_reports."""
    report = load_summary_report_sqlite(
        subject_id,
        report_date,
        source=source,
        calc_version=calc_version,
        min_measured_days=min_measured_days,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    payload_str = json.dumps(report, ensure_ascii=False)
    comp_status = str(report.get("comparison", {}).get("status", "insufficient_observations"))
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        conn.execute(
            """
            INSERT INTO weekly_reports (
                subject_id, report_date, calc_version, comparison_status, generated_at, report_payload
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (subject_id, report_date, calc_version) DO UPDATE SET
                comparison_status = excluded.comparison_status,
                generated_at = excluded.generated_at,
                report_payload = excluded.report_payload
            """,
            (subject_id, report_date.isoformat(), calc_version, comp_status, now_iso, payload_str),
        )
        conn.commit()
        row = conn.execute(
            "SELECT report_id FROM weekly_reports WHERE subject_id = ? AND report_date = ? AND calc_version = ?",
            (subject_id, report_date.isoformat(), calc_version),
        ).fetchone()
    return (int(row[0]) if row else 0, report)


def load_weekly_reports_sqlite(subject_id: int, limit: int = 12) -> list[dict]:
    with connect_sqlite() as conn:
        _check_subject_exists(conn, subject_id)
        rows = conn.execute(
            """
            SELECT report_id, report_date, calc_version, comparison_status, generated_at, report_payload
            FROM weekly_reports
            WHERE subject_id = ?
            ORDER BY report_date DESC, report_id DESC
            LIMIT ?
            """,
            (subject_id, limit),
        ).fetchall()
    return [
        {
            "report_id": str(rid),
            "report_date": rdate,
            "calc_version": ver,
            "comparison_status": status,
            "generated_at": gen_at,
            "report": json.loads(payload),
        }
        for rid, rdate, ver, status, gen_at, payload in rows
    ]
