import sys
import os
import csv
import time
import json
import uuid
import logging
import inspect
import argparse
import threading
import requests
import numpy as np
from collections import deque

# 1. common 폴더 및 현재 폴더 경로 자동 추가
current_dir = os.path.dirname(os.path.abspath(__file__))
common_dir = os.path.join(current_dir, 'common')
for p in (current_dir, common_dir):
    if p not in sys.path:
        sys.path.append(p)

from breath_signal_pipeline import (
    PointCloudPreprocessor,
    KalmanTracker3D,
    BreathingSignalPipeline,
    BreathEstimationResult,
    BRErrorComparator,
)
from fall_detector import (
    FallConfig,
    FallDetectionResult,
    MultiConditionFallDetector,
    SensorCoordinateTransform,
    parse_sensor_position_cfg,
)
from multi_radar_fusion import (
    MultiRadarFusionEngine,
    RadarSensorConfig,
    load_radar_calibration,
)

CLI_PORT = 'COM4'
DATA_PORT = 'COM3'
CLI_BAUD = 115200
DATA_BAUD = 921600
DEMO_NAME = 'Vital Signs with People Tracking'

DEFAULT_CFG_PATH = r'C:\capstone\radar_toolbox_4_20_00_07\source\ti\examples\Industrial_and_Personal_Electronics\Vital_Signs\Vital_Signs_With_People_Tracking\chirp_configs\vital_signs_ISK_2m.cfg'
LOCAL_CFG_PATH = os.path.join(current_dir, 'vital_signs_ISK_2m.cfg')
CFG_FILE_PATH = DEFAULT_CFG_PATH if os.path.exists(DEFAULT_CFG_PATH) else LOCAL_CFG_PATH

# =====================================================================
# [정현우 님(DB 서버) & 천채원 님(3D 웹 UI) 연동 설정]
# 서버 컴퓨터의 IP 주소와 포트 번호로 나중에 변경하세요!
# =====================================================================
DB_SERVER_URL_EVENT = "http://127.0.0.1:8000/api/v1/vital-events"      # 주의/응급 상세 로그 수신 주소
DB_SERVER_URL_SUMMARY = "http://127.0.0.1:8000/api/v1/vital-summary"   # 정상 요약 통계 수신 주소 (60초 주기)
REALTIME_SERVER_URL = "http://127.0.0.1:8000/api/v1/realtime-stream"   # 3D UI 실시간 스트리밍 수신 주소 (0.2초 주기)

SUMMARY_INTERVAL_SEC = 60       # 60초(1분)마다 정상 요약 통계 전송
REALTIME_INTERVAL_SEC = 0.2     # 0.2초마다 실시간 3D 위치 및 호흡 상태 전송 (화면 갱신 1초 이내 목표 달성)

# 로컬 백업 및 UI 연동 파일명 설정
EVENT_LOG_FILE = os.path.join(current_dir, "db_event_logs.jsonl")
SUMMARY_LOG_FILE = os.path.join(current_dir, "db_summary_stats.jsonl")
REALTIME_UI_FILE = os.path.join(current_dir, "realtime_ui_stream.json")
EXPERIMENT_LOG_DIR = os.path.join(current_dir, "experiment_logs")


def parse_frame_period_sec(cfg_path: str, default_sec: float = 0.09) -> float:
    """TI .cfg 파일의 frameCfg에서 프레임 주기(ms)를 읽어 초 단위로 반환"""
    try:
        with open(cfg_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith('frameCfg'):
                    parts = stripped.split()
                    if len(parts) >= 6:
                        period_ms = float(parts[5])
                        if period_ms > 0:
                            return period_ms / 1000.0
    except Exception:
        pass
    return default_sec


class ExperimentCSVLogger:
    """
    2차 멘토링 실험 일지 및 FFT vs Peak Detection 오프라인 재분석용 CSV 로거
    - 매 바이탈 패킷의 원시 breathWaveform(15샘플)과 각 알고리즘 추정치를 함께 저장
    """

    HEADER = [
        "timestamp",
        "frame_num",
        "label",
        "gt_bpm",
        "raw_points",
        "clustered_points",
        "track_x",
        "track_y",
        "track_z",
        "speed",
        "range_bin",
        "is_moving",
        "breath_dev",
        "ti_br",
        "pc_br_fft",
        "pc_br_peak",
        "pc_br_final",
        "fft_snr",
        "peak_count",
        "fft_peak_diff",
        "height_top_m",
        "fall_state",
        "fall_type",
        "fall_confidence",
        "status",
        "waveform_json",
    ]

    def __init__(self, log_dir: str = EXPERIMENT_LOG_DIR, label: str = "exp", enabled: bool = True):
        self.enabled = enabled
        self.label = label
        self.filepath = None
        self._file = None
        self._writer = None

        if self.enabled:
            os.makedirs(log_dir, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            safe_label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)
            self.filepath = os.path.join(log_dir, f"radar_{safe_label}_{ts}.csv")
            self._file = open(self.filepath, "w", newline="", encoding="utf-8-sig")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.HEADER)
            self._file.flush()

    def log_row(
        self,
        frame_num: int,
        gt_bpm: float | None,
        pc_stats: dict,
        target_info: dict,
        breath_dev: float,
        ti_br: float,
        est: BreathEstimationResult,
        status: str,
        waveform_chunk: np.ndarray | list | None,
        fall_res: FallDetectionResult | None = None,
    ) -> None:
        if not self.enabled or self._writer is None:
            return
        wave_list = np.round(np.asarray(waveform_chunk, dtype=float), 6).tolist() if waveform_chunk is not None else []
        self._writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            frame_num,
            self.label,
            "" if gt_bpm is None else gt_bpm,
            pc_stats.get("raw_count", 0),
            pc_stats.get("clustered_count", 0),
            target_info.get("x", 0.0),
            target_info.get("y", 0.0),
            target_info.get("z", 0.0),
            target_info.get("speed", 0.0),
            target_info.get("range_bin", 0),
            int(bool(target_info.get("is_moving", False))),
            round(breath_dev, 5),
            round(ti_br, 2),
            est.br_fft,
            est.br_peak,
            est.br_final,
            est.fft_snr,
            est.peak_count,
            est.fft_peak_diff,
            round(fall_res.height_top_m, 2) if fall_res else 0.0,
            fall_res.state if fall_res else "NORMAL",
            fall_res.fall_type if fall_res else "NONE",
            round(fall_res.confidence, 2) if fall_res else 0.0,
            status,
            json.dumps(wave_list),
        ])
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


class DBDispatcherForHyunwoo:
    """정현우 님의 14일 시계열 DB 최적화 구조 및 천채원 님의 실시간 3D UI에 맞춰 데이터를 전송하는 클래스"""

    def __init__(
        self,
        enable_http: bool = True,
        api_base: str = "http://127.0.0.1:8000",
        subject_id: int = 1,
        source_id: str = "radar-1",
        summary_interval_sec: int = SUMMARY_INTERVAL_SEC,
        frame_period_sec: float = 0.09,
    ):
        self.enable_http = enable_http
        base = api_base.rstrip("/")
        self.event_url = f"{base}/api/v1/vital-events"
        self.summary_url = f"{base}/api/v1/vital-summary"
        self.realtime_url = f"{base}/api/v1/realtime-stream"
        self.subject_id = int(subject_id)
        self.source_id = source_id
        self.summary_interval_sec = max(5, int(summary_interval_sec))
        self.frame_period_sec = float(frame_period_sec)
        self._msg_seq = 0
        self._run_tag = time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]

        # 리스트 대신 단일 숫자 변수만 선언 -> 메모리 공간 복잡도 O(1) 보장!
        self.br_sum = 0.0
        self.br_count = 0
        self.br_min = 999.0
        self.br_max = 0.0
        self.hr_sum = 0.0
        self.hr_count = 0

        self.active_frames = 0
        self.last_summary_time = time.time()

        # 주의/응급 지속 시간 측정용 변수
        self.abnormal_start_time = None
        self.last_event_sent_time = 0.0
        self.last_fall_event_sent_time = 0.0

        # 실시간 3D UI 스트리밍 주기 제어용 변수
        self.last_realtime_sent_time = 0.0
        self.last_reset_seq = 0
        self.pending_fall_reset = False
        self.last_layout_seq = 0
        self.pending_layout_reload = False

    def _next_message_id(self, prefix: str) -> str:
        self._msg_seq += 1
        return f"{prefix}-{self._run_tag}-{self._msg_seq:06d}"

    def _post_async(self, url, payload, is_realtime=False, log_filename=""):
        """레이더 시리얼 수신이 멈추지 않도록 백그라운드 스레드에서 HTTP POST 전송"""
        if not self.enable_http:
            return
        timeout_sec = 0.35 if is_realtime else 1.5
        try:
            res = requests.post(url, json=payload, timeout=timeout_sec)
            if is_realtime and res.status_code == 200:
                try:
                    ack = res.json()
                    seq = int(ack.get("reset_seq", 0) or 0)
                    if seq > self.last_reset_seq:
                        self.last_reset_seq = seq
                        self.pending_fall_reset = True
                    lseq = int(ack.get("layout_seq", 0) or 0)
                    if lseq > self.last_layout_seq:
                        self.last_layout_seq = lseq
                        self.pending_layout_reload = True
                except Exception:
                    pass
            elif not is_realtime:
                if res.status_code in [200, 201]:
                    print(f"   🚀 [DB 서버 전송 성공] -> {url}")
                else:
                    print(f"   ⚠️ [DB 서버 응답 코드: {res.status_code}] {res.text[:160]} (로컬 백업: {log_filename})")
        except requests.exceptions.RequestException:
            if not is_realtime:
                print(f"   💾 [DB 로컬 백업 완료] ({log_filename}에 저장됨 - 서버 연결 대기 중)")

    def send_to_server(self, url, payload, log_filename):
        """정현우 님 서버로 HTTP POST 전송 (서버 미구동 시 로컬 파일에 자동 백업)"""
        with open(log_filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

        if self.enable_http:
            threading.Thread(
                target=self._post_async,
                args=(url, payload, False, log_filename),
                daemon=True,
            ).start()

    def send_realtime_ui_stream(
        self,
        status,
        action_state,
        clean_br,
        clean_hr,
        breath_dev,
        target_info,
        valid_num_points,
        clean_pc,
        est: BreathEstimationResult | None = None,
        ti_br: float = 0.0,
        fall_res: FallDetectionResult | None = None,
        fusion_info: dict | None = None,
        point_cloud_tags: list[int] | None = None,
    ):
        """0.2초마다 3D 웹 대시보드(천채원 님) 및 융합/낙상 모듈(김나은/김유진 님)로 실시간 데이터 전송"""
        now = time.time()
        if now - self.last_realtime_sent_time < REALTIME_INTERVAL_SEC:
            return

        self.last_realtime_sent_time = now
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")

        pc_list = np.round(clean_pc[:, :3], 2).tolist() if len(clean_pc) > 0 else []

        vital_block = {
            "breath_rate": clean_br,
            "heart_rate": clean_hr,
            "breath_deviation": round(breath_dev, 5),
            "br_fft": est.br_fft if est else 0.0,
            "br_peak": est.br_peak if est else 0.0,
            "br_ti_board": round(ti_br, 1),
        }

        realtime_payload = {
            "packet_type": "REALTIME_UI_STREAM",
            "subject_id": self.subject_id,
            "source_id": self.source_id,
            "timestamp": timestamp_str,
            "status": status,               # NORMAL, WARNING, EMERGENCY, MEASURING
            "action": action_state,         # STANDING, SITTING, LYING, FALLEN, NONE
            "position": {
                "id": target_info["id"],
                "x": target_info["x"],
                "y": target_info["y"],
                "z": target_info["z"],
                "speed": target_info["speed"],
                "range_bin": target_info.get("range_bin", 0),
                "is_moving": target_info["is_moving"],
            },
            "vital": vital_block,
            "fall": fall_res.to_payload() if fall_res is not None else None,
            "valid_point_count": valid_num_points,
            "point_cloud": pc_list,
        }
        if fusion_info is not None:
            realtime_payload["fusion"] = fusion_info
        if point_cloud_tags is not None and len(point_cloud_tags) == len(pc_list):
            realtime_payload["point_cloud_tags"] = point_cloud_tags

        try:
            with open(REALTIME_UI_FILE, "w", encoding="utf-8") as f:
                json.dump(realtime_payload, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        if self.enable_http:
            threading.Thread(
                target=self._post_async,
                args=(self.realtime_url, realtime_payload, True),
                daemon=True,
            ).start()

    def send_fall_event(
        self,
        fall_res: FallDetectionResult,
        clean_br: float,
        clean_hr: float,
        breath_dev: float,
        target_info: dict,
        now_override: float | None = None,
    ) -> bool:
        """낙상 확정(FALL_CONFIRMED) 시 즉시 응급 이벤트 로그를 DB 서버로 전송 (15초 쿨다운)"""
        now = time.time() if now_override is None else float(now_override)
        if fall_res.state != "FALL_CONFIRMED":
            return False
        if not fall_res.newly_confirmed and (now - self.last_fall_event_sent_time) < 15.0:
            return False

        self.last_fall_event_sent_time = now
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")
        event_type = "SLOW_FALL_DETECTED" if fall_res.fall_type == "SLOW_FALL" else "FALL_DETECTED"
        event_payload = {
            "packet_type": "DETAILED_EVENT_LOG",
            "subject_id": self.subject_id,
            "source_id": self.source_id,
            "message_id": self._next_message_id("fall"),
            "timestamp": timestamp_str,
            "status_level": "EMERGENCY",
            "event_type": event_type,
            "duration_sec": round(max(0.0, fall_res.immobility_sec), 1),
            "breath_rate": clean_br if clean_br > 0 else None,
            "heart_rate": clean_hr if clean_hr > 0 else None,
            "breath_deviation": round(breath_dev, 5),
            "location": {
                "x": target_info["x"],
                "y": target_info["y"],
                "z": target_info["z"],
            },
        }
        print(f"\n🚨 [DB 전송 - 낙상 응급 이벤트] {fall_res.reason} -> {json.dumps(event_payload, ensure_ascii=False)}", flush=True)
        self.send_to_server(self.event_url, event_payload, EVENT_LOG_FILE)
        return True

    def handle_data(self, status, clean_br, clean_hr, breath_dev, target_info, now_override: float | None = None):
        now = time.time() if now_override is None else float(now_override)
        timestamp_str = time.strftime("%Y-%m-%d %H:%M:%S")

        if target_info["id"] is not None:
            self.active_frames += 1

        if status == "NORMAL" and clean_br > 0:
            self.br_sum += clean_br
            self.br_count += 1
            self.br_min = min(self.br_min, clean_br)
            self.br_max = max(self.br_max, clean_br)
            if clean_hr > 0:
                self.hr_sum += clean_hr
                self.hr_count += 1
            self.abnormal_start_time = None

        elif status in ["WARNING", "EMERGENCY"]:
            if self.abnormal_start_time is None:
                self.abnormal_start_time = now

            duration_sec = round(max(0.0, now - self.abnormal_start_time), 1)

            trigger_sec = 3.0 if status == "EMERGENCY" else 10.0
            if duration_sec >= trigger_sec and (now - self.last_event_sent_time >= 10.0):
                event_type = (
                    "APNEA_SUSPECTED"
                    if status == "EMERGENCY"
                    else ("BRADYPNEXIA_LOW" if clean_br <= 10.0 else "TACHYPNEXIA_HIGH")
                )

                event_payload = {
                    "packet_type": "DETAILED_EVENT_LOG",
                    "subject_id": self.subject_id,
                    "source_id": self.source_id,
                    "message_id": self._next_message_id("evt"),
                    "timestamp": timestamp_str,
                    "status_level": status,
                    "event_type": event_type,
                    "duration_sec": duration_sec,
                    "breath_rate": clean_br,
                    "heart_rate": clean_hr,
                    "breath_deviation": breath_dev,
                    "location": {
                        "x": target_info["x"],
                        "y": target_info["y"],
                        "z": target_info["z"],
                    },
                }
                print(f"\n🚨 [DB 전송 - 상세 이벤트 로그] {json.dumps(event_payload, ensure_ascii=False)}")
                self.send_to_server(self.event_url, event_payload, EVENT_LOG_FILE)
                self.last_event_sent_time = now

        if now - self.last_summary_time >= self.summary_interval_sec:
            if self.br_count > 0:
                avg_br = round(self.br_sum / self.br_count, 1)
                min_br = round(min(self.br_min, avg_br), 1)
                max_br = round(max(self.br_max, avg_br), 1)
                avg_hr = round(self.hr_sum / self.hr_count, 1) if self.hr_count > 0 else 0.0
                active_time_sec = min(
                    float(self.summary_interval_sec),
                    round(self.active_frames * self.frame_period_sec, 1),
                )

                summary_payload = {
                    "packet_type": "PERIODIC_SUMMARY_STATS",
                    "subject_id": self.subject_id,
                    "source_id": self.source_id,
                    "message_id": self._next_message_id("sum"),
                    "timestamp": timestamp_str,
                    "status_level": "NORMAL",
                    "period_seconds": self.summary_interval_sec,
                    "avg_breath_rate": avg_br,
                    "min_breath_rate": min_br,
                    "max_breath_rate": max_br,
                    "valid_sample_count": self.br_count,
                    "avg_heart_rate": avg_hr,
                    "active_time_sec": active_time_sec,
                }
                print(f"\n📊 [DB 전송 - 주기적 요약 통계] {json.dumps(summary_payload, ensure_ascii=False)}")
                self.send_to_server(self.summary_url, summary_payload, SUMMARY_LOG_FILE)

            self.br_sum = 0.0
            self.br_count = 0
            self.br_min = 999.0
            self.br_max = 0.0
            self.hr_sum = 0.0
            self.hr_count = 0
            self.active_frames = 0
            self.last_summary_time = now


class AdvancedVitalProcessor:
    """
    [김기은 님 핵심 파트] 5단계 PC 레이더 신호 처리 및 호흡(BR) 감지 프로세서
      1단계: Static Clutter Removal + ROI/SNR 필터 + DBSCAN 클러스터링
      2단계: 3D Kalman Filter 대상 추적 및 Range Bin 산출
      3단계: Phase Extraction & Unwrapping + 선형 드리프트 제거
      4단계: Median Filter + 0.1~0.5 Hz Butterworth Bandpass Filter
      5단계: FFT(Zero-padding) vs Peak Detection 동시 추정 + 안정화 + 상태 분류 (히스테리시스/디바운스 포함)
    """

    def __init__(
        self,
        fs: float = 1.0 / 0.09,
        window_sec: float = 20.0,
        min_window_sec: float = 10.0,
        smooth_size: int = 7,
        warning_hold_sec: float = 3.0,
        apnea_hold_sec: float = 5.0,
        recover_hold_sec: float = 1.5,
        apnea_dev_threshold: float = 0.012,
        pc_hold_frames: int = 20,
        sensor_height_m: float = 1.0,
        sensor_tilt_deg: float = 0.0,
        sensor_yaw_deg: float = 0.0,
        sensor_offset_xy: tuple[float, float] = (0.0, 0.0),
        cfg_sensor_height_m: float = 2.0,
        cfg_sensor_tilt_deg: float = 15.0,
        fall_confirm_sec: float = 3.0,
        rest_zones: list[dict] | None = None,
    ):
        self.fs = fs
        self.coord_transform = SensorCoordinateTransform(
            sensor_height_m=sensor_height_m,
            sensor_tilt_deg=sensor_tilt_deg,
            yaw_deg=sensor_yaw_deg,
            offset_xy=sensor_offset_xy,
        )
        self.cfg_sensor_height_m = float(cfg_sensor_height_m)
        self.cfg_sensor_tilt_deg = float(cfg_sensor_tilt_deg)
        self.fall_detector = MultiConditionFallDetector(
            FallConfig(
                confirm_immobility_sec=float(fall_confirm_sec),
                rest_zones=list(rest_zones or []),
            )
        )
        self.pc_preprocessor = PointCloudPreprocessor(
            roi={"x_min": -3.0, "x_max": 3.0, "y_min": 0.1, "y_max": 5.0, "z_min": -2.0, "z_max": 2.0},
            min_snr=1.0,
            dbscan_eps=0.50,
            dbscan_min_samples=3,
        )
        # 정지 착석 시 포인트가 수 초간 적게 나와도 트랙이 끊기지 않도록 max_missed_frames 여유 확보 (~7.2초)
        self.kalman_tracker = KalmanTracker3D(dt=1.0 / fs, max_missed_frames=80)
        self.breath_pipeline = BreathingSignalPipeline(
            fs=fs,
            window_sec=window_sec,
            min_window_sec=min_window_sec,
            lowcut_hz=0.10,
            highcut_hz=0.50,
            smooth_window=smooth_size,
        )
        # TI IWR6843 Vital Signs 15샘플 패킷 전용(16프레임당 10샘플 중첩 + 5신규 디시메이션 샘플 -> fs_wave ≈ 3.472Hz)
        self.ti_wave_fs = 5.0 / (16.0 * (1.0 / fs))
        self.ti_wave_pipeline = BreathingSignalPipeline(
            fs=self.ti_wave_fs,
            window_sec=window_sec,
            min_window_sec=min_window_sec,
            lowcut_hz=0.10,
            highcut_hz=0.50,
            smooth_window=smooth_size,
        )
        self._prev_ti_wave_chunk: np.ndarray | None = None
        # 초기 10초 워밍업 구간 보조용 TI 보드 BR/HR 버퍼
        self.ti_br_buffer = deque(maxlen=smooth_size)
        self.hr_buffer = deque(maxlen=smooth_size)

        # 정지 상태 프레임 간 유효점 순간 0 드롭 완화용 최근 포인트 클라우드 홀드 버퍼
        self.pc_hold_frames = pc_hold_frames
        self._last_valid_pc = np.empty((0, 5))
        self._empty_pc_streak = 0

        # 상태 판별 디바운스(연속 유지 시간) 파라미터 및 상태 변수
        self.warning_hold_sec = warning_hold_sec
        self.apnea_hold_sec = apnea_hold_sec
        self.recover_hold_sec = recover_hold_sec
        self.apnea_dev_threshold = apnea_dev_threshold

        self.stable_status = "MEASURING"
        self._pending_status: str | None = None
        self._pending_since: float | None = None
        self._no_target_since: float | None = None

    def process_point_cloud_and_track(self, raw_point_cloud, ti_track_data=None):
        """
        1~2단계: 포인트 클라우드 정적 노이즈 제거 + DBSCAN 클러스터링 + PC Kalman Filter 추적
        - 낙상/의심 상태에서 바닥 정지로 점군이 0개가 될 때 TI 보드의 고정된 이전 서있는 트랙으로
          복귀 오탐이 발생하지 않도록 live_world_pc(실측 점군)와 display_world_pc(화면 표시용)를 분리!
        """
        clean_pc, centroid, pc_stats = self.pc_preprocessor.filter_and_cluster(
            raw_point_cloud, prev_target_pos=self.kalman_tracker.position
        )

        # 낙상 의심/확정 중 바닥에 누워 정지해 있을 때는 TI 내부 트래커의 서있던 잔상 좌표 폴백을 차단
        fall_active = self.fall_detector.state in ("FALL_SUSPECTED", "FALL_CONFIRMED")
        measurement = centroid
        if (
            measurement is None
            and not fall_active
            and ti_track_data is not None
            and len(ti_track_data) > 0
        ):
            t = ti_track_data[0]
            measurement = SensorCoordinateTransform.cfg_track_to_sensor_xyz(
                (float(t[1]), float(t[2]), float(t[3])),
                cfg_sensor_height_m=self.cfg_sensor_height_m,
                cfg_sensor_tilt_deg=self.cfg_sensor_tilt_deg,
            )

        target_info_sensor = self.kalman_tracker.update(measurement)

        # 낙상 상태에서는 이전 서있던 홀드 점군을 지워 거짓 기립 복귀를 원천 차단
        if len(clean_pc) > 0:
            self._last_valid_pc = clean_pc
            self._empty_pc_streak = 0
            display_pc_sensor = clean_pc
        elif (
            not fall_active
            and target_info_sensor["id"] is not None
            and len(self._last_valid_pc) > 0
            and self._empty_pc_streak < self.pc_hold_frames
        ):
            self._empty_pc_streak += 1
            display_pc_sensor = self._last_valid_pc
        else:
            self._empty_pc_streak += 1
            if target_info_sensor["id"] is None or fall_active:
                self._last_valid_pc = np.empty((0, 5))
            display_pc_sensor = clean_pc

        # 센서 로컬 좌표 -> 바닥 기준 월드 좌표 변환
        live_world_pc = self.coord_transform.sensor_to_world_points(clean_pc)
        display_world_pc = self.coord_transform.sensor_to_world_points(display_pc_sensor)
        target_info = dict(target_info_sensor)
        if target_info["id"] is not None:
            w_xyz = self.coord_transform.sensor_to_world_xyz(
                (target_info_sensor["x"], target_info_sensor["y"], target_info_sensor["z"])
            )
            target_info["x"] = round(float(w_xyz[0]), 2)
            target_info["y"] = round(float(w_xyz[1]), 2)
            target_info["z"] = round(float(w_xyz[2]), 2)

        valid_num_points = len(display_world_pc)
        return display_world_pc, live_world_pc, valid_num_points, target_info, pc_stats

    def evaluate_fall(
        self,
        target_info_world: dict,
        world_pc: np.ndarray,
        now_sec: float | None = None,
    ) -> FallDetectionResult:
        """다중 조건(신장 급감·하강 속도·바닥 자세·무동작 지속) 기반 낙상 판별"""
        now = time.time() if now_sec is None else float(now_sec)
        return self.fall_detector.update(
            now_sec=now,
            target_info_world=target_info_world,
            world_pc=world_pc,
        )

    @staticmethod
    def combine_status(vital_status: str, fall_res: FallDetectionResult) -> str:
        """호흡 이상 상태와 낙상 판별 상태를 우선순위(EMERGENCY > WARNING > NORMAL/MEASURING)로 통합"""
        if fall_res.status_level == "EMERGENCY" or vital_status == "EMERGENCY":
            return "EMERGENCY"
        if fall_res.status_level == "WARNING" or vital_status == "WARNING":
            return "WARNING"
        return vital_status

    def estimate_posture(self, target_id, z_height):
        """바닥 기준 월드 Z 높이 기반 3D 아바타 자세(Action) 1차 추정"""
        if target_id is None:
            return "NONE"
        if z_height >= 1.15:
            return "STANDING"
        elif z_height >= 0.65:
            return "SITTING"
        else:
            return "LYING"

    def _update_debounced_status(self, raw_status: str, now_sec: float, target_present: bool) -> str:
        """
        단일 프레임 노이즈로 인한 상태 깜빡임(채터링)을 방지하기 위한 연속 유지 시간 기반 상태 전이
        - WARNING: 비정상 호흡수(10 미만 / 25 초과)가 warning_hold_sec(기본 3초) 이상 지속 시 전환
        - EMERGENCY: 대상자 존재 + 정지 상태에서 무호흡 의심 신호가 apnea_hold_sec(기본 5초) 이상 지속 시 전환
        - NORMAL 복귀: 정상 범위가 recover_hold_sec(기본 1.5초) 이상 유지 시 복귀
        """
        if not target_present and raw_status == "MEASURING":
            if self._no_target_since is None:
                self._no_target_since = now_sec
            elif now_sec - self._no_target_since >= 3.0:
                self.stable_status = "MEASURING"
                self._pending_status = None
                self._pending_since = None
            return self.stable_status
        else:
            self._no_target_since = None

        # 워밍업 단계에서 최초 정상 측정이 들어오면 즉시 NORMAL 진입
        if self.stable_status == "MEASURING":
            if raw_status == "NORMAL":
                self.stable_status = "NORMAL"
                self._pending_status = None
                self._pending_since = None
                return self.stable_status
            if raw_status == "MEASURING":
                self._pending_status = None
                self._pending_since = None
                return self.stable_status

        if raw_status == self.stable_status:
            self._pending_status = None
            self._pending_since = None
            return self.stable_status

        if self._pending_status != raw_status:
            self._pending_status = raw_status
            self._pending_since = now_sec
            return self.stable_status

        elapsed = now_sec - (self._pending_since if self._pending_since is not None else now_sec)
        if raw_status == "EMERGENCY":
            required = self.apnea_hold_sec
        elif raw_status == "WARNING":
            required = self.warning_hold_sec
        elif raw_status == "NORMAL":
            required = self.recover_hold_sec
        else:
            required = 3.0

        if elapsed >= required:
            self.stable_status = raw_status
            self._pending_status = None
            self._pending_since = None

        return self.stable_status

    def process_vitals(
        self,
        breath_waveform,
        raw_br_ti,
        raw_hr_ti,
        breath_dev,
        is_moving,
        valid_num_points,
        target_present: bool | None = None,
        now_sec: float | None = None,
    ):
        """
        3~5단계: 위상 언래핑 -> 0.1~0.5Hz BPF -> FFT / Peak Detection 추정 및 정상·주의·응급 판별
        - TI 보드가 트랙 일시 끊김 시 송신하는 all-zero(0 배열) 파형 유입을 차단해 버퍼 오염 방지
        - 연속 유지 시간 기반 디바운스로 정상 호흡 중 순간적인 상태 흔들림 방지
        """
        now = time.time() if now_sec is None else float(now_sec)
        if target_present is None:
            target_present = valid_num_points > 0

        # all-zero(유효 신호 없음) 파형 차단 후 PC 파이프라인 버퍼에 추가
        use_ti_wave = False
        if breath_waveform is not None and len(breath_waveform) > 0:
            wave_arr = np.asarray(breath_waveform)
            if np.iscomplexobj(wave_arr):
                has_signal = float(np.max(np.abs(wave_arr))) > 1e-8
            else:
                has_signal = float(np.max(np.abs(wave_arr))) > 1e-7
                use_ti_wave = (wave_arr.size == 15)
            if has_signal:
                if use_ti_wave:
                    self._push_ti_15sample_packet(wave_arr.astype(float))
                else:
                    self.breath_pipeline.push_samples(wave_arr, deduplicate=True)

        active_pipe = self.ti_wave_pipeline if (use_ti_wave or len(self.ti_wave_pipeline.raw_buffer) > 0) else self.breath_pipeline
        est = active_pipe.process_current_buffer(is_moving=is_moving)

        # 워밍업/비교용 TI 보드 출력값 버퍼 갱신
        if not is_moving and (6.0 <= raw_br_ti <= 35.0) and breath_dev >= 0.002:
            self.ti_br_buffer.append(raw_br_ti)
        if not is_moving and (40.0 <= raw_hr_ti <= 150.0) and breath_dev >= 0.002:
            self.hr_buffer.append(raw_hr_ti)

        # 최종 호흡수: PC 파이프라인 버퍼(10초 이상)가 준비되면 PC 자체 추정치 채택, 워밍업 중엔 TI 보조값 사용
        if est.is_valid and est.br_final > 0.0:
            clean_br = est.br_final
        elif len(self.ti_br_buffer) >= 3:
            clean_br = float(np.median(self.ti_br_buffer) * 0.6 + np.mean(self.ti_br_buffer) * 0.4)
        elif len(self.ti_br_buffer) > 0:
            clean_br = float(np.mean(self.ti_br_buffer))
        else:
            clean_br = 0.0

        clean_hr = float(np.median(self.hr_buffer)) if len(self.hr_buffer) > 0 else 0.0

        # 1차 프레임별 상태 산출 (대상자 존재 + 정지 + 유효 편차 급감 시 무호흡 후보)
        # 참고: TI IWR6843 Vital Signs에서 breath_dev == 0.0은 미감지(No Patient)이므로 제외
        if target_present and not is_moving and (0.0 < breath_dev < self.apnea_dev_threshold):
            raw_status = "EMERGENCY"
        elif clean_br == 0.0:
            raw_status = "MEASURING"
        elif clean_br < 10.0 or clean_br > 25.0:
            raw_status = "WARNING"
        else:
            raw_status = "NORMAL"

        # 2차 연속 유지 시간(디바운스) 필터로 최종 안정화 상태 결정
        status = self._update_debounced_status(raw_status, now_sec=now, target_present=target_present)

        return round(clean_br, 1), round(clean_hr, 1), status, est

    def _push_ti_15sample_packet(self, arr: np.ndarray) -> None:
        """TI IWR6843 15샘플 순환 파형(16프레임 주기마다 이전 패킷과 10샘플 중첩 + 신규 5샘플) DC 연속 정합"""
        if self._prev_ti_wave_chunk is None:
            self._prev_ti_wave_chunk = arr.copy()
            self.ti_wave_pipeline.push_samples(arr, deduplicate=False)
            return
        if np.allclose(arr, self._prev_ti_wave_chunk, atol=1e-7):
            return
        # TI Vital Signs DSP는 매 패킷(16프레임=1.44초)마다 정확히 5개 디시메이션 샘플씩 전진(앞 10개는 직전 패킷 뒤 10개와 중첩)
        dc_shift = float(np.mean(self._prev_ti_wave_chunk[5:]) - np.mean(arr[:10]))
        aligned = arr + dc_shift
        self._prev_ti_wave_chunk = aligned
        self.ti_wave_pipeline.push_samples(aligned[10:], deduplicate=False)


def load_subject_rest_zones(
    api_base: str,
    subject_id: int,
    layout_file: str | None = None,
    enable_http: bool = True,
) -> list[dict]:
    """대상자 맞춤형 공간 레이아웃 JSON 또는 백엔드 API에서 침대·소파 rest_zones를 불러옵니다."""
    if layout_file and os.path.exists(layout_file):
        try:
            with open(layout_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            zones = data.get("fall_detector_config", {}).get("rest_zones", [])
            if isinstance(zones, list):
                return zones
        except Exception:
            pass
    if enable_http:
        try:
            url = f"{api_base.rstrip('/')}/api/v1/subjects/{int(subject_id)}/room-layout"
            res = requests.get(url, timeout=0.6)
            if res.status_code == 200:
                data = res.json()
                zones = data.get("fall_detector_config", {}).get("rest_zones", [])
                if isinstance(zones, list):
                    return zones
        except Exception:
            pass
    return []


# =====================================================================
# 모드 1: 실시간 레이더(TI IWR6843ISK) 실행
# =====================================================================

def run_live_radar(args):
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    from gui_parser import UARTParser
    import demo_defines

    demo_name = getattr(demo_defines, 'DEMO_VITALS', DEMO_NAME)
    cfg_path = args.cfg if args.cfg else CFG_FILE_PATH
    frame_period_sec = parse_frame_period_sec(cfg_path, default_sec=0.09)
    cfg_height_m, cfg_tilt_deg = parse_sensor_position_cfg(cfg_path)
    fs = 1.0 / frame_period_sec
    initial_rest_zones = load_subject_rest_zones(
        args.api_url, args.subject_id, layout_file=args.room_layout, enable_http=not args.no_http
    )
    if initial_rest_zones:
        print(f"🏠 대상자 맞춤형 공간 rest_zones {len(initial_rest_zones)}개 로드 완료 (침대·소파 오탐 차단 활성)", flush=True)

    parser = UARTParser(type='DoubleCOMPort')
    processor = AdvancedVitalProcessor(
        fs=fs,
        window_sec=args.window_sec,
        min_window_sec=10.0,
        sensor_height_m=args.sensor_height,
        sensor_tilt_deg=args.sensor_tilt,
        sensor_yaw_deg=args.sensor_yaw,
        sensor_offset_xy=(args.sensor_offset_x, args.sensor_offset_y),
        cfg_sensor_height_m=cfg_height_m,
        cfg_sensor_tilt_deg=cfg_tilt_deg,
        fall_confirm_sec=args.fall_confirm_sec,
        rest_zones=initial_rest_zones,
    )
    db_dispatcher = DBDispatcherForHyunwoo(
        enable_http=not args.no_http,
        api_base=args.api_url,
        subject_id=args.subject_id,
        source_id=args.source_id,
        summary_interval_sec=args.summary_interval,
        frame_period_sec=frame_period_sec,
    )
    csv_logger = ExperimentCSVLogger(log_dir=args.log_dir, label=args.label, enabled=not args.no_csv)
    comparator = BRErrorComparator(target_error_bpm=2.0)

    print(f"📡 COM 포트 연결 시도 중... (CLI={args.cli_port}@{CLI_BAUD}, DATA={args.data_port}@{DATA_BAUD})", flush=True)
    try:
        sig = list(inspect.signature(parser.connectComPorts).parameters.keys())
        if sig == ['cliCom', 'cliBaud', 'dataCom', 'dataBaud']:
            parser.connectComPorts(args.cli_port, CLI_BAUD, args.data_port, DATA_BAUD)
        else:
            parser.connectComPorts(args.cli_port, args.data_port, CLI_BAUD, DATA_BAUD)
    except Exception as exc:
        print(f"❌ COM 포트 열기 실패: {exc}", flush=True)
        print("   → 다른 프로그램(TI Visualizer 등)이 포트를 사용 중인지, 포트 번호가 맞는지 확인하세요.", flush=True)
        csv_logger.close()
        raise SystemExit(1)

    if not args.skip_cfg:
        print(f"📄 설정 파일 전송 중: {cfg_path}", flush=True)
        with open(cfg_path, 'r', encoding='utf-8', errors='ignore') as f:
            cfg_lines = f.readlines()
        # 이전 세션 잔여 버퍼 비우기
        try:
            parser.dataCom.reset_input_buffer()
            parser.cliCom.reset_input_buffer()
        except Exception:
            pass
        parser.sendCfg(cfg_lines)

        if getattr(parser, 'comError', 0):
            print("\n❌ 레이더 보드로부터 CLI 응답이 없습니다 (Timeout)!", flush=True)
            print("   다음을 확인한 뒤 다시 실행해 주세요:", flush=True)
            print("   1) IWR6843ISK 보드의 물리 리셋 버튼(NRST)을 한 번 눌렀다 떼기 (또는 USB 뺐다 다시 꽂기)", flush=True)
            print("   2) CLI/DATA 포트 번호가 뒤바뀌지 않았는지 확인 (Enhanced=CLI, Standard=DATA)", flush=True)
            print("   3) 보드 스위치가 Functional Mode(S1.1=OFF)인지 확인", flush=True)
            csv_logger.close()
            raise SystemExit(1)

        # sensorStart 이후 실제 데이터 포트에서 스트림이 올라오는지 초기 확인 (재설정 시 TI 펌웨어 멈춤 감지)
        time.sleep(0.35)
        try:
            waiting = parser.dataCom.in_waiting
        except Exception:
            waiting = 1
        if waiting == 0:
            time.sleep(0.5)
            try:
                waiting = parser.dataCom.in_waiting
            except Exception:
                waiting = 1
        if waiting == 0:
            print("\n⚠️ sensorStart 이후 레이더 데이터 포트(DATA)에서 신호가 올라오지 않습니다!", flush=True)
            print("   → TI Vital Signs 펌웨어 특성상 재실행 전 보드의 NRST(리셋) 버튼을 한 번 눌러야 정상 재시작됩니다.", flush=True)
            print("   → 지금 보드의 NRST 버튼을 한 번 눌렀다 뗀 뒤 다시 실행해 주세요.\n", flush=True)
    else:
        print("⏩ --skip-cfg: 이미 동작 중인 레이더 스트림에 바로 연결합니다.", flush=True)
        try:
            parser.dataCom.reset_input_buffer()
        except Exception:
            pass

    print(
        f"✅ 설정 완료! (fs={fs:.2f} Hz, 센서설치={args.sensor_height:.2f}m/{args.sensor_tilt:.1f}°, "
        f"낙상확정={args.fall_confirm_sec:.1f}s, 윈도우={args.window_sec}s, 실험라벨='{args.label}')",
        flush=True,
    )
    if csv_logger.filepath:
        print(f"-> 실험 CSV 자동 저장 위치: {csv_logger.filepath}", flush=True)
    print("-> 5단계 PC 파이프라인 작동 중 (레이더 앞 0.5~2.0m 위치에서 확인, Ctrl+C로 종료)\n", flush=True)

    last_br = 0.0
    last_hr = 0.0
    last_dev = 0.0
    last_status = "MEASURING"
    last_est: BreathEstimationResult | None = None
    last_ti_br = 0.0
    frame_rx_count = 0
    error_count = 0

    try:
        while True:
            try:
                output_dict = parser.readAndParseUartDoubleCOMPort(demo=demo_name)
            except Exception as exc:
                error_count += 1
                if error_count <= 5 or error_count % 50 == 0:
                    print(f"⚠️ 프레임 파싱 예외 (#{error_count}): {type(exc).__name__}: {exc}", flush=True)
                time.sleep(0.05)
                continue

            if not output_dict:
                time.sleep(0.01)
                continue

            frame_rx_count += 1
            frame_num = output_dict.get('frameNum', 0)
            raw_targets = output_dict.get('numDetectedTracks', 0)
            raw_pc = output_dict.get('pointCloud', None)
            ti_tracks = output_dict.get('trackData', None)

            # 관리자 웹에서 응급 확인/낙상 해제 버튼을 누른 경우 즉시 상태 초기화
            if db_dispatcher.pending_fall_reset:
                db_dispatcher.pending_fall_reset = False
                processor.fall_detector.reset()
                print("ℹ️ [관리자 확인] 웹 대시보드에서 낙상 응급 상태가 해제되었습니다.", flush=True)

            # 공간 배치 스튜디오에서 레이아웃이 수정된 경우 rest_zones 실시간 반영
            if db_dispatcher.pending_layout_reload:
                db_dispatcher.pending_layout_reload = False
                updated_zones = load_subject_rest_zones(
                    args.api_url, args.subject_id, layout_file=args.room_layout, enable_http=not args.no_http
                )
                processor.fall_detector.cfg.rest_zones = updated_zones
                print(f"🏠 [공간 배치 동기화] 침대·소파 rest_zones {len(updated_zones)}개가 실시간 반영되었습니다.", flush=True)

            # 1~2단계: PC 포인트 클라우드 노이즈 제거(DBSCAN) + Kalman Filter 추적 + 바닥(월드) 좌표 변환
            clean_pc, live_world_pc, valid_num_points, target_info, pc_stats = processor.process_point_cloud_and_track(
                raw_pc, ti_track_data=ti_tracks
            )

            # 매 프레임 다중 조건 낙상 판별 (반드시 현재 프레임 실측 점군 live_world_pc만 전달!)
            fall_res = processor.evaluate_fall(target_info, live_world_pc)
            action_state = fall_res.posture

            # 바닥에 쓰러져 계속 누워있어 동적 반사점이 0개가 되어도 마지막 낙상 위치에 아바타와 응급 상태 고정 유지!
            if fall_res.fallen_position is not None and (target_info["id"] is None or len(live_world_pc) < 3):
                fx, fy, fz = fall_res.fallen_position
                target_info = {
                    **target_info,
                    "id": 0,
                    "x": round(float(fx), 2),
                    "y": round(float(fy), 2),
                    "z": round(float(fz), 2),
                    "speed": 0.0,
                    "is_moving": False,
                }

            if fall_res.state == "FALL_CONFIRMED":
                db_dispatcher.send_fall_event(fall_res, last_br, last_hr, last_dev, target_info)

            # 3~5단계: 호흡 파형 신호 처리 (FFT vs Peak Detection 동시 추정)
            if 'vitals' in output_dict:
                v = output_dict['vitals']
                raw_br_ti = float(v.get('breathRate', 0.0))
                raw_hr_ti = float(v.get('heartRate', 0.0))
                breath_dev = float(v.get('breathDeviation', 0.0))
                breath_wave = v.get('breathWaveform', [])

                target_present = (target_info["id"] is not None) or (raw_targets > 0) or (valid_num_points >= 3)
                clean_br, clean_hr, vital_status, est = processor.process_vitals(
                    breath_wave, raw_br_ti, raw_hr_ti, breath_dev,
                    target_info["is_moving"], valid_num_points,
                    target_present=target_present,
                )
                last_br, last_hr, last_dev, last_status, last_est, last_ti_br = (
                    clean_br, clean_hr, breath_dev, vital_status, est, raw_br_ti
                )
                combined_status = processor.combine_status(vital_status, fall_res)

                if est.is_valid:
                    comparator.add_record(
                        br_fft=est.br_fft,
                        br_peak=est.br_peak,
                        br_final=est.br_final,
                        br_ti=raw_br_ti,
                        gt_bpm=args.gt_bpm,
                    )

                active_buf_pipe = (
                    processor.ti_wave_pipeline
                    if len(processor.ti_wave_pipeline.raw_buffer) > 0
                    else processor.breath_pipeline
                )
                buf_pct = min(100, int(len(active_buf_pipe.raw_buffer) / active_buf_pipe.min_samples * 100))
                fall_tag = f" | 낙상:{fall_res.state}({fall_res.height_top_m:.2f}m)" if fall_res.state != "NORMAL" else f" | 신장:{fall_res.height_top_m:.2f}m"
                print(
                    f"[Frame {frame_num:5d}] 유효점:{valid_num_points:2d} | 위치:({target_info['x']:5.2f},{target_info['y']:4.2f},{target_info['z']:5.2f})m"
                    f"{fall_tag} | 자세:{action_state:<8} | "
                    f"FFT:{est.br_fft:5.1f} / Peak:{est.br_peak:5.1f} -> 최종:{clean_br:5.1f} BPM "
                    f"(버퍼:{buf_pct:3d}%) | [{combined_status}]",
                    flush=True,
                )

                csv_logger.log_row(
                    frame_num=frame_num,
                    gt_bpm=args.gt_bpm,
                    pc_stats=pc_stats,
                    target_info=target_info,
                    breath_dev=breath_dev,
                    ti_br=raw_br_ti,
                    est=est,
                    status=combined_status,
                    waveform_chunk=breath_wave,
                    fall_res=fall_res,
                )

                if raw_targets > 0 or target_info["id"] is not None:
                    db_dispatcher.handle_data(vital_status, clean_br, clean_hr, round(breath_dev, 5), target_info)
            else:
                combined_status = processor.combine_status(last_status, fall_res)
                if frame_rx_count == 1 or frame_rx_count % 10 == 0 or fall_res.state != "NORMAL":
                    print(
                        f"[Frame {frame_num:5d}] (점군) 유효점:{valid_num_points:2d} | "
                        f"위치:({target_info['x']:5.2f},{target_info['y']:4.2f},{target_info['z']:5.2f})m | "
                        f"신장:{fall_res.height_top_m:.2f}m | 자세:{action_state:<8} | 낙상:{fall_res.state} | "
                        f"호흡:{last_br:4.1f} BPM [{combined_status}]",
                        flush=True,
                    )

            single_fusion_info = {
                "mode": "SINGLE",
                "active_sensor_count": 1,
                "registered_sensor_count": 1,
                "primary_vital_source": args.source_id,
                "overlap_voxel_count": 0,
                "blind_spot_recovered": False,
                "sensors": [
                    {
                        "source_id": args.source_id,
                        "sensor_index": 1,
                        "connected": True,
                        "raw_point_count": int(pc_stats.get("raw_count", 0)),
                        "cluster_point_count": int(pc_stats.get("clustered_count", 0)),
                        "breath_rate": last_br,
                        "breath_deviation": round(last_dev, 5),
                        "fft_snr": round(float(last_est.fft_snr), 2) if last_est else 0.0,
                        "mount": {
                            "x": round(args.sensor_offset_x, 2),
                            "y": round(args.sensor_offset_y, 2),
                            "z": round(args.sensor_height, 2),
                            "tilt_deg": round(args.sensor_tilt, 1),
                            "yaw_deg": round(args.sensor_yaw, 1),
                        },
                    }
                ],
            }

            # vitals TLV 유무와 관계없이 매 프레임(0.2초 주기) 실시간 좌표/점군/낙상/호흡 상태를 웹 대시보드로 전송
            db_dispatcher.send_realtime_ui_stream(
                combined_status, action_state, last_br, last_hr, last_dev,
                target_info, valid_num_points, clean_pc, est=last_est, ti_br=last_ti_br,
                fall_res=fall_res, fusion_info=single_fusion_info,
                point_cloud_tags=[1] * len(clean_pc),
            )

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n프로그램을 종료합니다.")
    finally:
        # 종료 시 sensorStop 전송 및 시리얼 포트 안전 닫기
        try:
            if getattr(parser, 'cliCom', None) and parser.cliCom.is_open:
                parser.cliCom.write(b'sensorStop\n')
                time.sleep(0.05)
                parser.cliCom.close()
        except Exception:
            pass
        try:
            if getattr(parser, 'dataCom', None) and parser.dataCom.is_open:
                parser.dataCom.close()
        except Exception:
            pass
        csv_logger.close()
        print("\n" + comparator.format_report())
        if csv_logger.filepath:
            print(f"💾 저장된 실험 CSV 파일: {csv_logger.filepath}")


# =====================================================================
# 모드 1-B: 듀얼 레이더(2대 TI IWR6843ISK) 3D 공간 정합 · 실시간 융합 실행
# =====================================================================

def _connect_and_configure_uart(cli_port: str, data_port: str, cfg_path: str, skip_cfg: bool, tag: str):
    from gui_parser import UARTParser

    parser = UARTParser(type='DoubleCOMPort')
    print(f"📡 [{tag}] COM 포트 연결 시도 중... (CLI={cli_port}@{CLI_BAUD}, DATA={data_port}@{DATA_BAUD})", flush=True)
    sig = list(inspect.signature(parser.connectComPorts).parameters.keys())
    if sig == ['cliCom', 'cliBaud', 'dataCom', 'dataBaud']:
        parser.connectComPorts(cli_port, CLI_BAUD, data_port, DATA_BAUD)
    else:
        parser.connectComPorts(cli_port, data_port, CLI_BAUD, DATA_BAUD)

    if not skip_cfg:
        print(f"📄 [{tag}] 설정 파일 전송 중: {cfg_path}", flush=True)
        with open(cfg_path, 'r', encoding='utf-8', errors='ignore') as f:
            cfg_lines = f.readlines()
        try:
            parser.dataCom.reset_input_buffer()
            parser.cliCom.reset_input_buffer()
        except Exception:
            pass
        parser.sendCfg(cfg_lines)
        if getattr(parser, 'comError', 0):
            raise RuntimeError(f"[{tag}] 레이더 CLI 응답 Timeout (NRST 리셋 및 포트 번호 확인 필요)")
    else:
        try:
            parser.dataCom.reset_input_buffer()
        except Exception:
            pass
    return parser


def run_dual_live_radars(args):
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    import demo_defines

    demo_name = getattr(demo_defines, 'DEMO_VITALS', DEMO_NAME)
    cfg1_path = args.cfg if args.cfg else CFG_FILE_PATH
    cfg2_path = args.radar2_cfg if args.radar2_cfg else cfg1_path
    frame_period_sec = parse_frame_period_sec(cfg1_path, default_sec=0.09)
    cfg1_h, cfg1_t = parse_sensor_position_cfg(cfg1_path)
    cfg2_h, cfg2_t = parse_sensor_position_cfg(cfg2_path)
    fs = 1.0 / frame_period_sec

    if args.calibration_file and os.path.exists(args.calibration_file):
        sensor_configs = load_radar_calibration(args.calibration_file)
        print(f"📐 외부 정합 파일 로드 완료: {args.calibration_file} ({len(sensor_configs)}대)", flush=True)
    else:
        sensor_configs = [
            RadarSensorConfig(
                source_id=args.source_id,
                sensor_height_m=args.sensor_height,
                sensor_tilt_deg=args.sensor_tilt,
                yaw_deg=args.sensor_yaw,
                offset_xy=(args.sensor_offset_x, args.sensor_offset_y),
                cfg_sensor_height_m=cfg1_h,
                cfg_sensor_tilt_deg=cfg1_t,
            ),
            RadarSensorConfig(
                source_id=args.radar2_source_id,
                sensor_height_m=args.radar2_height,
                sensor_tilt_deg=args.radar2_tilt,
                yaw_deg=args.radar2_yaw,
                offset_xy=(args.radar2_offset_x, args.radar2_offset_y),
                cfg_sensor_height_m=cfg2_h,
                cfg_sensor_tilt_deg=cfg2_t,
            ),
        ]

    initial_rest_zones = load_subject_rest_zones(
        args.api_url, args.subject_id, layout_file=args.room_layout, enable_http=not args.no_http
    )
    if initial_rest_zones:
        print(f"🏠 대상자 맞춤형 공간 rest_zones {len(initial_rest_zones)}개 로드 완료 (침대·소파 오탐 차단 활성)", flush=True)

    fusion_engine = MultiRadarFusionEngine(
        sensor_configs=sensor_configs,
        fs=fs,
        window_sec=args.window_sec,
        min_window_sec=10.0,
        fall_confirm_sec=args.fall_confirm_sec,
        rest_zones=initial_rest_zones,
    )
    db_dispatcher = DBDispatcherForHyunwoo(
        enable_http=not args.no_http,
        api_base=args.api_url,
        subject_id=args.subject_id,
        source_id=f"{args.source_id}-fused",
        summary_interval_sec=args.summary_interval,
        frame_period_sec=frame_period_sec,
    )
    csv_logger = ExperimentCSVLogger(log_dir=args.log_dir, label=f"dual_{args.label}", enabled=not args.no_csv)

    parsers = []
    try:
        p1 = _connect_and_configure_uart(args.cli_port, args.data_port, cfg1_path, args.skip_cfg, args.source_id)
        parsers.append(p1)
        p2 = _connect_and_configure_uart(args.radar2_cli_port, args.radar2_data_port, cfg2_path, args.skip_cfg, args.radar2_source_id)
        parsers.append(p2)
    except Exception as exc:
        print(f"❌ 듀얼 레이더 연결 실패: {exc}", flush=True)
        for p in parsers:
            try:
                p.cliCom.close()
                p.dataCom.close()
            except Exception:
                pass
        csv_logger.close()
        raise SystemExit(1)

    stop_event = threading.Event()
    fusion_lock = threading.Lock()
    frame_counter = [0]

    def _reader_worker(u_parser, src_id: str):
        while not stop_event.is_set():
            try:
                out = u_parser.readAndParseUartDoubleCOMPort(demo=demo_name)
            except Exception:
                time.sleep(0.03)
                continue
            if not out:
                time.sleep(0.008)
                continue

            with fusion_lock:
                if db_dispatcher.pending_fall_reset:
                    db_dispatcher.pending_fall_reset = False
                    fusion_engine.reset_fall()
                    print("ℹ️ [관리자 확인] 웹 대시보드에서 듀얼 레이더 낙상 응급 상태가 해제되었습니다.", flush=True)

                if db_dispatcher.pending_layout_reload:
                    db_dispatcher.pending_layout_reload = False
                    updated_zones = load_subject_rest_zones(
                        args.api_url, args.subject_id, layout_file=args.room_layout, enable_http=not args.no_http
                    )
                    fusion_engine.fall_detector.cfg.rest_zones = updated_zones
                    print(f"🏠 [공간 배치 동기화] 듀얼 레이더 rest_zones {len(updated_zones)}개가 실시간 반영되었습니다.", flush=True)

                frame_counter[0] += 1
                f_idx = frame_counter[0]
                res = fusion_engine.update_sensor(
                    source_id=src_id,
                    raw_point_cloud=out.get('pointCloud', None),
                    ti_track_data=out.get('trackData', None),
                    vitals_dict=out.get('vitals', None),
                    compute=True,
                )
                if res is None:
                    continue

                if res.fall_res.state == "FALL_CONFIRMED":
                    db_dispatcher.send_fall_event(
                        res.fall_res, res.clean_br, res.clean_hr, res.breath_dev, res.target_info
                    )

                if 'vitals' in out:
                    if res.target_info["id"] is not None or res.valid_num_points > 0:
                        db_dispatcher.handle_data(
                            res.vital_status, res.clean_br, res.clean_hr, res.breath_dev, res.target_info
                        )
                    csv_logger.log_row(
                        frame_num=int(out.get('frameNum', f_idx)),
                        gt_bpm=args.gt_bpm,
                        pc_stats=res.pc_stats,
                        target_info=res.target_info,
                        breath_dev=res.breath_dev,
                        ti_br=res.ti_br,
                        est=res.vital_est,
                        status=res.status,
                        waveform_chunk=out['vitals'].get('breathWaveform', []),
                        fall_res=res.fall_res,
                    )
                    print(
                        f"[DUAL:{res.fusion_info['mode']} #{f_idx:5d} via {src_id}] "
                        f"센서:{res.fusion_info['active_sensor_count']}/2 | 유효점:{res.valid_num_points:2d} | "
                        f"위치:({res.target_info['x']:5.2f},{res.target_info['y']:4.2f},{res.target_info['z']:5.2f})m | "
                        f"신장:{res.fall_res.height_top_m:.2f}m | 자세:{res.action:<8} | "
                        f"호흡:{res.clean_br:4.1f} BPM(주센서:{res.fusion_info['primary_vital_source']}) [{res.status}]",
                        flush=True,
                    )

                tags = [int(t) for t in res.tagged_world_pc[:, 5].tolist()] if len(res.tagged_world_pc) > 0 else []
                db_dispatcher.send_realtime_ui_stream(
                    res.status, res.action, res.clean_br, res.clean_hr, res.breath_dev,
                    res.target_info, res.valid_num_points, res.display_world_pc,
                    est=res.vital_est, ti_br=res.ti_br, fall_res=res.fall_res,
                    fusion_info=res.fusion_info, point_cloud_tags=tags,
                )

    t1 = threading.Thread(target=_reader_worker, args=(parsers[0], args.source_id), daemon=True)
    t2 = threading.Thread(target=_reader_worker, args=(parsers[1], args.radar2_source_id), daemon=True)
    print("🚀 듀얼 60GHz mmWave 레이더 3D 공간 정합 · 실시간 융합 파이프라인 가동 시작! (Ctrl+C 종료)\n", flush=True)
    t1.start()
    t2.start()

    try:
        while True:
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n듀얼 레이더 융합 프로그램을 종료합니다.")
    finally:
        stop_event.set()
        t1.join(timeout=1.5)
        t2.join(timeout=1.5)
        for p in parsers:
            try:
                if getattr(p, 'cliCom', None) and p.cliCom.is_open:
                    p.cliCom.write(b'sensorStop\n')
                    time.sleep(0.05)
                    p.cliCom.close()
            except Exception:
                pass
            try:
                if getattr(p, 'dataCom', None) and p.dataCom.is_open:
                    p.dataCom.close()
            except Exception:
                pass
        csv_logger.close()


# =====================================================================
# 모드 2: 녹화 CSV 오프라인 재분석 및 오차 비교 (--replay <csv>)
# =====================================================================

def run_replay_mode(args):
    csv_path = args.replay
    if not os.path.exists(csv_path):
        print(f"❌ CSV 파일을 찾을 수 없습니다: {csv_path}")
        return

    fs = 1.0 / 0.09
    processor = AdvancedVitalProcessor(
        fs=fs,
        window_sec=args.window_sec,
        min_window_sec=10.0,
        sensor_height_m=args.sensor_height,
        sensor_tilt_deg=args.sensor_tilt,
        fall_confirm_sec=args.fall_confirm_sec,
    )
    comparator = BRErrorComparator(target_error_bpm=2.0)

    print(f"📂 [CSV 오프라인 재분석 모드] 파일: {csv_path} (윈도우={args.window_sec}s)\n")
    rows_processed = 0
    suspected_count = 0
    confirmed_count = 0
    sim_t = 0.0

    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wave_str = row.get("waveform_json", "[]")
            try:
                wave_chunk = json.loads(wave_str)
            except Exception:
                wave_chunk = []

            is_moving = bool(int(row.get("is_moving", 0)))
            ti_br = float(row.get("ti_br", 0.0) or 0.0)
            breath_dev = float(row.get("breath_dev", 0.05) or 0.05)
            n_pts = int(row.get("clustered_points", 0) or 0)
            tx = float(row.get("track_x", 0.0) or 0.0)
            ty = float(row.get("track_y", 1.0) or 1.0)
            tz = float(row.get("track_z", 0.9) or 0.9)
            spd = float(row.get("speed", 0.0) or 0.0)
            has_world_h = "height_top_m" in row and row["height_top_m"] not in ("", None)
            if not has_world_h:
                w_xyz = processor.coord_transform.sensor_to_world_xyz((tx, ty, tz))
                tx, ty, tz = float(w_xyz[0]), float(w_xyz[1]), float(w_xyz[2])
                h_top = tz + 0.25
            else:
                h_top = float(row["height_top_m"])

            if n_pts >= 3:
                zs = np.linspace(max(0.10, tz - 0.15), max(tz, h_top), n_pts)
                world_pc = np.column_stack([
                    np.full(n_pts, tx), np.full(n_pts, ty), zs, np.zeros(n_pts), np.full(n_pts, 12.0)
                ])
            else:
                world_pc = np.empty((0, 5))

            fall_res = processor.evaluate_fall(
                {"id": 0, "x": tx, "y": ty, "z": tz, "speed": spd, "horiz_speed": spd, "is_moving": is_moving},
                world_pc,
                now_sec=sim_t,
            )
            if fall_res.state == "FALL_SUSPECTED":
                suspected_count += 1
            elif fall_res.state == "FALL_CONFIRMED":
                confirmed_count += 1

            row_gt = row.get("gt_bpm", "")
            gt_bpm = args.gt_bpm if args.gt_bpm is not None else (float(row_gt) if row_gt not in ("", None) else None)

            if wave_chunk:
                _, _, _, est = processor.process_vitals(
                    wave_chunk, ti_br, 0.0, breath_dev, is_moving, n_pts, target_present=True, now_sec=sim_t
                )
                rows_processed += 1
                if est.is_valid:
                    comparator.add_record(
                        br_fft=est.br_fft,
                        br_peak=est.br_peak,
                        br_final=est.br_final,
                        br_ti=ti_br if ti_br > 0 else None,
                        gt_bpm=gt_bpm,
                    )
            sim_t += 1.44

    print(f"처리된 패킷 수: {rows_processed}개 | 낙상 의심(FALL_SUSPECTED): {suspected_count}회 | 낙상 확정(FALL_CONFIRMED): {confirmed_count}회")
    print(comparator.format_report())


def build_arg_parser():
    p = argparse.ArgumentParser(description="TI IWR6843ISK 5단계 PC 신호 처리 및 1대/2대 3D 정합·융합 시스템")
    p.add_argument("--cli-port", default=CLI_PORT, help=f"Radar #1 CLI COM 포트 (기본: {CLI_PORT})")
    p.add_argument("--data-port", default=DATA_PORT, help=f"Radar #1 DATA COM 포트 (기본: {DATA_PORT})")
    p.add_argument("--cfg", default=None, help="Radar #1 .cfg 파일 경로")
    p.add_argument("--skip-cfg", action="store_true", help="설정 재전송 없이 이미 동작 중인 레이더에 바로 연결")
    p.add_argument("--sensor-height", type=float, default=1.0, help="Radar #1 설치 높이(m, 책상=1.0 / 벽면=2.0)")
    p.add_argument("--sensor-tilt", type=float, default=0.0, help="Radar #1 하향 기울기 각도(deg, 수평=0 / 벽면=15)")
    p.add_argument("--sensor-yaw", type=float, default=0.0, help="Radar #1 수평 방위각(deg, 기본: 0)")
    p.add_argument("--sensor-offset-x", type=float, default=0.0, help="Radar #1 월드 X 오프셋(m, 기본: 0.0)")
    p.add_argument("--sensor-offset-y", type=float, default=0.0, help="Radar #1 월드 Y 오프셋(m, 기본: 0.0)")

    # 2대 레이더(Dual-Radar) 확장 옵션
    p.add_argument("--radar2-cli-port", default=None, help="Radar #2 CLI COM 포트 (지정 시 2대 실시간 3D 정합·융합 가동)")
    p.add_argument("--radar2-data-port", default=None, help="Radar #2 DATA COM 포트")
    p.add_argument("--radar2-source-id", default="radar-2", help="Radar #2 센서 식별자 (기본: radar-2)")
    p.add_argument("--radar2-cfg", default=None, help="Radar #2 .cfg 파일 경로 (기본: Radar #1과 동일)")
    p.add_argument("--radar2-height", type=float, default=2.0, help="Radar #2 설치 높이(m, 기본: 2.0)")
    p.add_argument("--radar2-tilt", type=float, default=15.0, help="Radar #2 하향 기울기 각도(deg, 기본: 15.0)")
    p.add_argument("--radar2-yaw", type=float, default=90.0, help="Radar #2 수평 방위각(deg, 교차 배치 기본: 90.0)")
    p.add_argument("--radar2-offset-x", type=float, default=2.2, help="Radar #2 월드 X 위치(m, 기본: 2.2)")
    p.add_argument("--radar2-offset-y", type=float, default=2.0, help="Radar #2 월드 Y 위치(m, 기본: 2.0)")
    p.add_argument("--calibration-file", default=None, help="다중 레이더 3D 정합 JSON 파일 경로 (radar_calibration.json)")
    p.add_argument("--room-layout", default=None, help="대상자 맞춤형 공간 레이아웃 JSON 경로 (rest_zones 자동 반영)")

    p.add_argument("--fall-confirm-sec", type=float, default=3.0, help="낙상 후 바닥 무동작 확정 시간(초, 기본: 3.0)")
    p.add_argument("--api-url", default="http://127.0.0.1:8000", help="백엔드 FastAPI 서버 주소 (기본: http://127.0.0.1:8000)")
    p.add_argument("--subject-id", type=int, default=1, help="모니터링 대상자 ID (기본: 1)")
    p.add_argument("--source-id", default="radar-1", help="Radar #1 센서 식별자 (기본: radar-1)")
    p.add_argument("--summary-interval", type=int, default=SUMMARY_INTERVAL_SEC, help="요약 통계 DB 전송 주기(초, 기본: 60)")
    p.add_argument("--window-sec", type=float, default=20.0, help="호흡수 추정 슬라이딩 윈도우 길이(초, 기본: 20.0)")
    p.add_argument("--gt-bpm", type=float, default=None, help="실험 시 실제 정답 호흡수(BPM) — 입력 시 오차 비교표 자동 생성")
    p.add_argument("--label", default="wall_2m", help="실험 조건 라벨 (예: wall_2m, diag_2m, ceiling_2m)")
    p.add_argument("--log-dir", default=EXPERIMENT_LOG_DIR, help="CSV 실험 로그 저장 폴더 경로")
    p.add_argument("--no-csv", action="store_true", help="CSV 실험 로그 저장 비활성화")
    p.add_argument("--no-http", action="store_true", help="DB/웹 서버 HTTP 전송 비활성화")
    p.add_argument("--replay", default=None, help="저장된 CSV 실험 파일을 오프라인으로 재분석해 FFT vs Peak 및 낙상 검증")
    return p


def main():
    args = build_arg_parser().parse_args()
    if args.replay:
        run_replay_mode(args)
    elif args.radar2_cli_port and args.radar2_data_port:
        run_dual_live_radars(args)
    else:
        run_live_radar(args)


if __name__ == '__main__':
    main()
