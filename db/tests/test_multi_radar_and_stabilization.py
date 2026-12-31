"""Tests for single-radar hardware CSV stabilization, 2-radar 3D registration/fusion, and live weekly report APIs."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fall_detector import FallConfig, MultiConditionFallDetector, SensorCoordinateTransform
from multi_radar_fusion import (
    MultiRadarCalibrator,
    MultiRadarFusionEngine,
    RadarSensorConfig,
    load_radar_calibration,
    save_radar_calibration,
    simulate_dual_vs_single_benchmark,
)
from my_radar_extractor import AdvancedVitalProcessor
from vital_api import app, clear_realtime_streams


class RealHardwareCSVStabilizationTests(unittest.TestCase):
    """Verify zero false FALL_SUSPECTED / FALL_CONFIRMED and clean overlap-aligned BR on all 12/23 hardware CSVs."""

    def test_all_real_captured_csvs_produce_zero_false_fall_suspected_or_confirmed(self):
        log_dir = REPO_ROOT / "experiment_logs"
        csv_files = sorted(log_dir.glob("radar_wall_2m_*.csv"))
        if not csv_files:
            self.skipTest("No real radar CSV files present")

        total_rows = 0
        for csv_path in csv_files:
            det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
            tf = SensorCoordinateTransform(sensor_height_m=1.0, sensor_tilt_deg=0.0)
            t = 0.0
            with open(csv_path, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    total_rows += 1
                    n_pts = int(row.get("clustered_points") or 0)
                    tx = float(row["track_x"])
                    ty = float(row["track_y"])
                    tz = float(row["track_z"])
                    if "height_top_m" in row and row["height_top_m"] not in ("", None):
                        h_top = float(row["height_top_m"])
                    else:
                        tx, ty, tz = tf.sensor_to_world_xyz((tx, ty, tz))
                        h_top = tz + 0.25

                    if n_pts >= 3:
                        zs = np.linspace(max(0.10, tz - 0.15), max(tz, h_top), n_pts)
                        pc = np.column_stack([
                            np.full(n_pts, tx),
                            np.full(n_pts, ty),
                            zs,
                            np.zeros(n_pts),
                            np.full(n_pts, 12.0),
                        ])
                    else:
                        pc = np.empty((0, 5))

                    spd = float(row["speed"])
                    info = {
                        "id": 0,
                        "x": tx,
                        "y": ty,
                        "z": tz,
                        "speed": spd,
                        "horiz_speed": spd,
                        "is_moving": bool(int(row["is_moving"])),
                    }
                    res = det.update(t, info, world_pc=pc)
                    self.assertEqual(
                        res.state,
                        "NORMAL",
                        f"False fall state {res.state} in {csv_path.name} frame {row.get('frame_num')}: {res.reason}",
                    )
                    t += 1.44

        self.assertGreater(total_rows, 300)

    def test_overlap_aligned_ti_15sample_waveform_eliminates_sawtooth_divergence(self):
        csv_path = REPO_ROOT / "experiment_logs" / "radar_wall_2m_20261223_220449.csv"
        if not csv_path.is_file():
            self.skipTest("220449 CSV not present")

        proc = AdvancedVitalProcessor(fs=1.0 / 0.09, sensor_height_m=1.0, sensor_tilt_deg=0.0)
        diffs = []
        finals = []
        t = 0.0
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                wave = json.loads(row["waveform_json"])
                is_mov = bool(int(row["is_moving"]))
                ti_br = float(row["ti_br"] or 0.0)
                dev = float(row["breath_dev"] or 0.05)
                n_pts = int(row["clustered_points"] or 0)
                clean_br, _, _, est = proc.process_vitals(
                    wave, ti_br, 70.0, dev, is_mov, n_pts, target_present=True, now_sec=t
                )
                if est.is_valid and est.br_fft > 0 and est.br_peak > 0:
                    diffs.append(abs(est.br_fft - est.br_peak))
                    finals.append(clean_br)
                t += 1.44

        self.assertTrue(finals)
        self.assertLess(float(np.mean(diffs)), 2.2)
        self.assertTrue(10.0 <= float(np.mean(finals)) <= 15.0)


class MultiRadarRegistrationAndFusionTests(unittest.TestCase):
    def test_6dof_world_to_sensor_roundtrip(self):
        tf = SensorCoordinateTransform(
            sensor_height_m=2.1,
            sensor_tilt_deg=15.0,
            yaw_deg=135.0,
            offset_xy=(2.4, 3.1),
        )
        for pt_world in [(0.3, 1.4, 1.55), (-0.5, 2.1, 0.35), (1.1, 0.9, 0.92)]:
            local = tf.world_to_sensor_xyz(pt_world)
            recovered = tf.sensor_to_world_xyz(local)
            np.testing.assert_allclose(recovered, pt_world, atol=1e-6)

    def test_kabsch_extrinsic_autocalibration_and_json_persistence(self):
        r1 = RadarSensorConfig("radar-1", sensor_height_m=2.0, sensor_tilt_deg=15.0, yaw_deg=0.0, offset_xy=(0.0, 0.0))
        yaw2 = RadarSensorConfig.yaw_from_aim((2.5, 2.2), (0.0, 2.2))
        self.assertAlmostEqual(yaw2, 90.0, places=2)
        r2_true = RadarSensorConfig("radar-2", sensor_height_m=2.0, sensor_tilt_deg=15.0, yaw_deg=yaw2, offset_xy=(2.5, 2.2))

        tf1 = SensorCoordinateTransform(2.0, 15.0, 0.0, (0.0, 0.0))
        tf2 = SensorCoordinateTransform(2.0, 15.0, yaw2, (2.5, 2.2))
        landmarks = [(-0.3, 1.2, 1.1), (0.7, 1.4, 1.1), (0.5, 2.6, 1.1), (-0.4, 2.4, 1.1)]
        obs1 = [tf1.world_to_sensor_xyz(p) for p in landmarks]
        obs2 = [tf2.world_to_sensor_xyz(p) for p in landmarks]

        cal_cfg, fit = MultiRadarCalibrator.calibrate_secondary_radar(r1, "radar-2", 2.0, 15.0, obs1, obs2)
        self.assertAlmostEqual(cal_cfg.yaw_deg, r2_true.yaw_deg, places=2)
        self.assertAlmostEqual(cal_cfg.offset_xy[0], 2.5, places=3)
        self.assertAlmostEqual(cal_cfg.offset_xy[1], 2.2, places=3)
        self.assertLess(fit["rmse_m"], 1e-3)

        with tempfile.TemporaryDirectory() as tmp:
            cal_file = Path(tmp) / "radar_calibration.json"
            save_radar_calibration(cal_file, [r1, cal_cfg])
            loaded = load_radar_calibration(cal_file)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[1].source_id, "radar-2")
            self.assertAlmostEqual(loaded[1].yaw_deg, 90.0, places=2)

    def test_dual_radar_recovers_furniture_occluded_slow_fall(self):
        bench = simulate_dual_vs_single_benchmark()
        self.assertFalse(bench["occluded_slow_fall_single_detected"])
        self.assertTrue(bench["occluded_slow_fall_dual_detected"])

    def test_cross_sensor_apnea_suppression_and_true_apnea_detection(self):
        r1 = RadarSensorConfig("radar-1", 1.5, 10.0, 0.0, (0.0, 0.0))
        r2 = RadarSensorConfig("radar-2", 1.5, 10.0, 90.0, (2.0, 1.5))
        engine = MultiRadarFusionEngine([r1, r2], apnea_hold_sec=5.0)
        tf1 = SensorCoordinateTransform(1.5, 10.0, 0.0, (0.0, 0.0))
        tf2 = SensorCoordinateTransform(1.5, 10.0, 90.0, (2.0, 1.5))

        zs = np.linspace(0.85, 1.35, 6)
        wpts = np.column_stack([np.full(6, 0.1), np.full(6, 1.5), zs])
        pc1 = np.column_stack([np.array([tf1.world_to_sensor_xyz(p) for p in wpts]), np.zeros(6), np.full(6, 12.0)])
        pc2 = np.column_stack([np.array([tf2.world_to_sensor_xyz(p) for p in wpts]), np.zeros(6), np.full(6, 16.0)])

        # 1) Radar 1 sees side-aspect weak deviation (0.004 < 0.012), while Radar 2 sees clear 15.5 BPM (0.055)
        t = 0.0
        for _ in range(70):
            v1 = {"breathRate": 0.0, "heartRate": 72.0, "breathDeviation": 0.004, "breathWaveform": []}
            v2 = {"breathRate": 15.5, "heartRate": 72.0, "breathDeviation": 0.055, "breathWaveform": []}
            engine.update_sensor("radar-1", pc1, vitals_dict=v1, now_sec=t, compute=False)
            res = engine.update_sensor("radar-2", pc2, vitals_dict=v2, now_sec=t, compute=True)
            t += 0.10

        self.assertIsNotNone(res)
        self.assertEqual(res.fusion_info["mode"], "DUAL_FUSED")
        self.assertEqual(res.fusion_info["primary_vital_source"], "radar-2")
        self.assertEqual(res.status, "NORMAL", "Side-aspect occlusion on 1 radar must not false-alarm APNEA!")

        # 2) Both radars simultaneously observe breath-holding (dev=0.004) for >5.0s -> must confirm EMERGENCY
        for _ in range(60):
            v_hold = {"breathRate": 15.5, "heartRate": 72.0, "breathDeviation": 0.004, "breathWaveform": []}
            engine.update_sensor("radar-1", pc1, vitals_dict=v_hold, now_sec=t, compute=False)
            res = engine.update_sensor("radar-2", pc2, vitals_dict=v_hold, now_sec=t, compute=True)
            t += 0.10

        self.assertEqual(res.status, "EMERGENCY")

        # 3) Radar 2 disconnects (>1.2s stale) -> graceful fallback to SINGLE mode
        t += 2.0
        v_ok = {"breathRate": 15.0, "heartRate": 72.0, "breathDeviation": 0.050, "breathWaveform": []}
        for _ in range(20):
            res = engine.update_sensor("radar-1", pc1, vitals_dict=v_ok, now_sec=t, compute=True)
            t += 0.10
        self.assertEqual(res.fusion_info["mode"], "SINGLE")
        self.assertEqual(res.fusion_info["active_sensor_count"], 1)


class MultiSourceAPIAndWeeklyArchiveTests(unittest.TestCase):
    def setUp(self):
        clear_realtime_streams()
        self.addCleanup(clear_realtime_streams)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        db_path = str(Path(self.tmpdir.name) / "multi_radar_api.db")
        self.env = patch.dict(
            os.environ,
            {
                "VITAL_DB_BACKEND": "sqlite",
                "VITAL_SQLITE_PATH": db_path,
                "VITAL_DEFAULT_SUBJECT_ID": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_concurrent_two_process_radar_streams_auto_fuse_on_backend(self):
        t0 = datetime(2026, 12, 31, 5, 0, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 31, 5, 0, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 31, 5, 0, 1, 200000, tzinfo=timezone.utc)

        pkt1 = {
            "packet_type": "REALTIME_UI_STREAM",
            "subject_id": 1,
            "source_id": "radar-1",
            "timestamp": "2026-12-31 14:00:00",
            "status": "NORMAL",
            "action": "STANDING",
            "position": {"id": 0, "x": 0.2, "y": 1.4, "z": 1.0, "speed": 0.03, "is_moving": False},
            "vital": {"breath_rate": 14.0, "heart_rate": 70.0, "breath_deviation": 0.02},
            "valid_point_count": 2,
            "point_cloud": [[0.2, 1.4, 1.1], [0.2, 1.4, 1.3]],
        }
        pkt2 = {
            "packet_type": "REALTIME_UI_STREAM",
            "subject_id": 1,
            "source_id": "radar-2",
            "timestamp": "2026-12-31 14:00:01",
            "status": "NORMAL",
            "action": "STANDING",
            "position": {"id": 0, "x": 0.4, "y": 1.6, "z": 1.0, "speed": 0.02, "is_moving": False},
            "vital": {"breath_rate": 16.0, "heart_rate": 72.0, "breath_deviation": 0.06},
            "valid_point_count": 4,
            "point_cloud": [[0.4, 1.6, 0.9], [0.4, 1.6, 1.1], [0.4, 1.6, 1.3], [0.4, 1.6, 1.5]],
        }

        with patch("vital_api._utc_now", side_effect=[t0, t1, t2]):
            self.assertEqual(self.client.post("/api/v1/realtime-stream", json=pkt1).status_code, 200)
            self.assertEqual(self.client.post("/api/v1/realtime-stream", json=pkt2).status_code, 200)
            body = self.client.get("/api/v1/realtime-stream", params={"subject_id": 1}).json()

        self.assertTrue(body["connected"])
        frame = body["frame"]
        self.assertEqual(frame["fusion"]["mode"], "DUAL_FUSED")
        self.assertEqual(frame["fusion"]["active_sensor_count"], 2)
        self.assertEqual(frame["fusion"]["primary_vital_source"], "radar-2")
        self.assertEqual(len(frame["point_cloud"]), 6)
        self.assertEqual(frame["point_cloud_tags"], [1, 1, 2, 2, 2, 2])
        self.assertEqual(frame["vital"]["breath_rate"], 15.5)

    def test_weekly_report_generate_and_list_archive_and_dashboard_wiring(self):
        # Subject 2 is seeded from care_monitor_subjects.json with 14 days ending 2026-11-08 (report_date 2026-11-09)
        gen = self.client.post(
            "/api/v1/weekly-reports/generate",
            params={"subject_id": 2, "report_date": "2026-11-09"},
        )
        self.assertEqual(gen.status_code, 201)
        data = gen.json()
        self.assertTrue(data["saved"])
        self.assertEqual(data["report"]["comparison"]["status"], "ready")

        listed = self.client.get("/api/v1/weekly-reports", params={"subject_id": 2}).json()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["report_date"], "2026-11-09")

        html = self.client.get("/").text
        self.assertIn("convertApiSummaryToDashboardReport", html)
        self.assertIn("spaceFusionMode", html)
        self.assertIn("generateWeeklyButton", html)


if __name__ == "__main__":
    unittest.main()
