"""One-click unified launcher for the WHO jumping (후점핑) Capstone system.

Starts:
  1. FastAPI Backend + 3D Care Web Dashboard (http://127.0.0.1:8000/?live=1)
  2. Local DB persistence (PostgreSQL 17/18 or zero-config SQLite fallback)
  3. Live TI IWR6843ISK Radar Signal & Fall Pipeline (COM4 / COM3)

Usage examples:
  # Live TI IWR6843ISK radar connected to COM4 (CLI) / COM3 (DATA)
  python run_system.py --cli-port COM4 --data-port COM3 --open-browser

  # Backend + 3D Web Dashboard only
  python run_system.py --server-only

  # Force PostgreSQL (requires PGPASSWORD env var or pgpass)
  python run_system.py --db postgres --cli-port COM4 --data-port COM3
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DB_DIR = ROOT_DIR / "db"


def _probe_postgres() -> tuple[bool, str]:
    """Quickly test whether PostgreSQL is reachable and has the expected schema."""
    sys.path.insert(0, str(DB_DIR))
    try:
        from postgres_db import connect_db
        with connect_db() as conn:
            row = conn.execute(
                "SELECT to_regclass('public.subjects'), to_regclass('public.vital_summaries')"
            ).fetchone()
            if not row or row[0] is None or row[1] is None:
                return False, "PostgreSQL 연결은 되었으나 capstone 테이블이 아직 생성되지 않았습니다."
            return True, "PostgreSQL 연결 확인 완료"
    except Exception as exc:
        return False, f"PostgreSQL 미연결 ({type(exc).__name__})"


def _resolve_db_backend(requested: str) -> str:
    if requested == "sqlite":
        return "sqlite"
    if requested == "postgres":
        ok, msg = _probe_postgres()
        if not ok:
            print(f"❌ PostgreSQL 모드 요청됨, 그러나 연결 실패: {msg}")
            print("   PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD 환경변수를 확인하거나 --db sqlite 로 실행하세요.")
            raise SystemExit(1)
        print(f"✅ DB 백엔드: PostgreSQL ({msg})")
        return "postgres"

    # auto mode
    ok, msg = _probe_postgres()
    if ok:
        print(f"✅ DB 백엔드 자동 선택: PostgreSQL ({msg})")
        return "postgres"
    sqlite_path = os.getenv("VITAL_SQLITE_PATH", str(ROOT_DIR / "data" / "capstone_local.db"))
    print(f"ℹ️  {msg} -> 제로설정 로컬 SQLite DB로 자동 전환합니다.")
    print(f"   SQLite 경로: {sqlite_path}")
    print("   (PostgreSQL 17 전환 시 PGPASSWORD 설정 후 --db postgres 로 실행)")
    return "sqlite"


def _wait_for_health(base_url: str, timeout_sec: float = 15.0) -> bool:
    deadline = time.time() + timeout_sec
    url = f"{base_url}/api/v1/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="후점핑(WHO jumping) 통합 시스템 원클릭 실행기")
    p.add_argument("--host", default="127.0.0.1", help="API/웹 서버 호스트 (기본: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="API/웹 서버 포트 (기본: 8000)")
    p.add_argument("--db", choices=("auto", "sqlite", "postgres"), default="auto",
                   help="DB 백엔드 선택 (기본: auto — PostgreSQL 미연결 시 SQLite 자동 사용)")
    p.add_argument("--subject-id", type=int, default=1, help="기본 모니터링 대상자 ID (기본: 1)")
    p.add_argument("--source-id", default="radar-1", help="레이더 센서 식별자 (기본: radar-1)")

    p.add_argument("--server-only", action="store_true", help="백엔드 API + 3D 웹 대시보드 서버만 단독 실행")
    p.add_argument("--cli-port", default="COM4", help="Radar #1 CLI COM 포트 (기본: COM4)")
    p.add_argument("--data-port", default="COM3", help="Radar #1 DATA COM 포트 (기본: COM3)")
    p.add_argument("--cfg", default=None, help="레이더 .cfg 파일 경로")
    p.add_argument("--skip-cfg", action="store_true", help="설정 재전송 없이 이미 동작 중인 레이더에 바로 연결")
    p.add_argument("--sensor-height", type=float, default=1.0, help="Radar #1 설치 높이(m, 책상=1.0 / 벽면=2.0)")
    p.add_argument("--sensor-tilt", type=float, default=0.0, help="Radar #1 하향 기울기 각도(deg, 수평=0 / 벽면=15)")
    p.add_argument("--sensor-yaw", type=float, default=0.0, help="Radar #1 수평 방위각(deg, 기본: 0)")
    p.add_argument("--sensor-offset-x", type=float, default=0.0, help="Radar #1 월드 X 위치(m, 기본: 0.0)")
    p.add_argument("--sensor-offset-y", type=float, default=0.0, help="Radar #1 월드 Y 위치(m, 기본: 0.0)")

    # 2대 레이더(Dual-Radar) 3D 공간 정합 · 융합 실행 옵션
    p.add_argument("--radar2-cli-port", default=None, help="Radar #2 CLI COM 포트 (지정 시 2대 실시간 3D 정합·융합 가동)")
    p.add_argument("--radar2-data-port", default=None, help="Radar #2 DATA COM 포트")
    p.add_argument("--radar2-source-id", default="radar-2", help="Radar #2 센서 식별자 (기본: radar-2)")
    p.add_argument("--radar2-cfg", default=None, help="Radar #2 .cfg 파일 경로")
    p.add_argument("--radar2-height", type=float, default=2.0, help="Radar #2 설치 높이(m, 기본: 2.0)")
    p.add_argument("--radar2-tilt", type=float, default=15.0, help="Radar #2 하향 기울기 각도(deg, 기본: 15.0)")
    p.add_argument("--radar2-yaw", type=float, default=90.0, help="Radar #2 수평 방위각(deg, 교차 배치 기본: 90.0)")
    p.add_argument("--radar2-offset-x", type=float, default=2.2, help="Radar #2 월드 X 위치(m, 기본: 2.2)")
    p.add_argument("--radar2-offset-y", type=float, default=2.0, help="Radar #2 월드 Y 위치(m, 기본: 2.0)")
    p.add_argument("--calibration-file", default=None, help="다중 레이더 정합 JSON 파일 경로")

    p.add_argument("--fall-confirm-sec", type=float, default=3.0, help="낙상 후 바닥 무동작 확정 시간(초, 기본: 3.0)")
    p.add_argument("--summary-interval", type=int, default=60, help="요약 통계 DB 전송 주기(초, 기본: 60)")
    p.add_argument("--no-csv", action="store_true", help="실험 CSV 로깅 비활성화")
    p.add_argument("--open-browser", action="store_true", help="서버 기동 후 브라우저 자동 열기")
    return p


def main() -> int:
    if hasattr(signal, "SIGBREAK"):
        def _handle_break(_sig, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, _handle_break)

    args = build_parser().parse_args()
    db_backend = _resolve_db_backend(args.db)
    base_url = f"http://{args.host}:{args.port}"

    env = os.environ.copy()
    env["VITAL_DB_BACKEND"] = db_backend
    env["VITAL_DEFAULT_SUBJECT_ID"] = str(args.subject_id)
    env["PYTHONPATH"] = str(DB_DIR) + os.pathsep + env.get("PYTHONPATH", "")

    server_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "vital_api:app",
        "--app-dir",
        str(DB_DIR),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--no-access-log",
    ]

    print("=" * 72)
    print("🚀 [후점핑] 통합 돌봄 모니터링 시스템 시작")
    print(f"   • 3D 관제 웹 대시보드 : {base_url}/?live=1  (로그인 화면: {base_url}/)")
    print(f"   • FastAPI 문서(Swagger): {base_url}/docs")
    print(f"   • 상태 확인(Health)    : {base_url}/api/v1/health")
    print(f"   • DB 백엔드            : {db_backend}")
    print("=" * 72)

    server_proc = subprocess.Popen(server_cmd, cwd=str(ROOT_DIR), env=env)
    radar_proc: subprocess.Popen | None = None

    try:
        if not _wait_for_health(base_url, timeout_sec=15.0):
            print("❌ API 서버가 제한 시간 내에 응답하지 않았습니다.")
            return 1
        print(f"✅ API + 3D 웹 서버 기동 완료: {base_url}/?live=1")

        if args.open_browser:
            webbrowser.open(f"{base_url}/?live=1")

        if not args.server_only:
            radar_cmd = [
                sys.executable,
                str(ROOT_DIR / "my_radar_extractor.py"),
                "--api-url",
                base_url,
                "--subject-id",
                str(args.subject_id),
                "--source-id",
                args.source_id,
                "--summary-interval",
                str(args.summary_interval),
            ]
            if args.no_csv:
                radar_cmd.append("--no-csv")

            radar_cmd.extend([
                "--cli-port",
                args.cli_port,
                "--data-port",
                args.data_port,
                "--sensor-height",
                str(args.sensor_height),
                "--sensor-tilt",
                str(args.sensor_tilt),
                "--sensor-yaw",
                str(args.sensor_yaw),
                "--sensor-offset-x",
                str(args.sensor_offset_x),
                "--sensor-offset-y",
                str(args.sensor_offset_y),
                "--fall-confirm-sec",
                str(args.fall_confirm_sec),
            ])
            if args.cfg:
                radar_cmd.extend(["--cfg", args.cfg])
            if args.skip_cfg:
                radar_cmd.append("--skip-cfg")
            if args.calibration_file:
                radar_cmd.extend(["--calibration-file", args.calibration_file])
            if args.radar2_cli_port and args.radar2_data_port:
                radar_cmd.extend([
                    "--radar2-cli-port",
                    args.radar2_cli_port,
                    "--radar2-data-port",
                    args.radar2_data_port,
                    "--radar2-source-id",
                    args.radar2_source_id,
                    "--radar2-height",
                    str(args.radar2_height),
                    "--radar2-tilt",
                    str(args.radar2_tilt),
                    "--radar2-yaw",
                    str(args.radar2_yaw),
                    "--radar2-offset-x",
                    str(args.radar2_offset_x),
                    "--radar2-offset-y",
                    str(args.radar2_offset_y),
                ])
                if args.radar2_cfg:
                    radar_cmd.extend(["--radar2-cfg", args.radar2_cfg])
                print(
                    f"📡 듀얼 TI IWR6843ISK 레이더 3D 정합·융합 연결 시작 "
                    f"(Radar1={args.cli_port}/{args.data_port}, Radar2={args.radar2_cli_port}/{args.radar2_data_port})"
                )
            else:
                print(
                    f"📡 실제 TI IWR6843ISK 레이더(단일) 연결 시작 "
                    f"(CLI={args.cli_port}, DATA={args.data_port}, 설치={args.sensor_height:.2f}m/{args.sensor_tilt:.0f}°)"
                )

            radar_proc = subprocess.Popen(radar_cmd, cwd=str(ROOT_DIR), env=env)

        print("ℹ️  종료하려면 Ctrl+C 를 누르세요.\n")
        while True:
            if server_proc.poll() is not None:
                print(f"⚠️ API 서버가 종료되었습니다 (exit={server_proc.returncode}).")
                return server_proc.returncode or 0
            if radar_proc is not None and radar_proc.poll() is not None:
                print(f"ℹ️ 레이더 파이프라인이 종료되었습니다 (exit={radar_proc.returncode}).")
                return radar_proc.returncode or 0
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n🛑 종료 신호를 받았습니다. 프로세스를 안전하게 정리합니다...")
        return 0
    finally:
        for proc in (radar_proc, server_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("✅ 모든 프로세스가 종료되었습니다.")


if __name__ == "__main__":
    raise SystemExit(main())
