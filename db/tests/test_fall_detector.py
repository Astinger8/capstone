"""Tests for multi-condition fall detection, coordinate calibration, Kalman damping, and API wiring."""

import csv
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from breath_signal_pipeline import KalmanTracker3D
from fall_detector import (
    FallConfig,
    MultiConditionFallDetector,
    SensorCoordinateTransform,
)
from vital_api import app, clear_realtime_streams


def _make_person_pc(x: float, y: float, z_top: float, z_span: float = 0.55, n: int = 10) -> np.ndarray:
    """Create a synthetic clustered world point cloud whose 90th percentile Z is near z_top."""
    zs = np.linspace(max(0.05, z_top - z_span), z_top, n)
    xs = np.full(n, x)
    ys = np.full(n, y)
    doppler = np.zeros(n)
    snr = np.full(n, 14.0)
    return np.column_stack([xs, ys, zs, doppler, snr])


class CoordinateAndKalmanTests(unittest.TestCase):
    def test_wall_mount_coordinate_transform_and_inverse(self):
        tf = SensorCoordinateTransform(sensor_height_m=2.0, sensor_tilt_deg=15.0)
        # Target directly along radar boresight at 2.0m distance
        world = tf.sensor_to_world_xyz((0.0, 2.0, 0.0))
        expected_y = 2.0 * math.cos(math.radians(15.0))
        expected_z = 2.0 - 2.0 * math.sin(math.radians(15.0))
        self.assertAlmostEqual(world[0], 0.0, places=4)
        self.assertAlmostEqual(world[1], expected_y, places=4)
        self.assertAlmostEqual(world[2], expected_z, places=4)

        # Round-trip inverse from TI GTRACK world frame back to sensor-local frame
        recovered = SensorCoordinateTransform.cfg_track_to_sensor_xyz(world, 2.0, 15.0)
        np.testing.assert_allclose(recovered, [0.0, 2.0, 0.0], atol=1e-5)

    def test_kalman_damping_prevents_flyaway_on_missed_frames(self):
        kf = KalmanTracker3D(dt=0.09, max_missed_frames=50)
        # Feed 10 frames moving at +0.8 m/s along Y
        for i in range(10):
            state = kf.update(np.array([0.0, 1.0 + i * 0.072, 0.0]))
        last_y = state["y"]
        # Now lose measurements for 30 frames: must damp and NOT fly away to 5+ meters
        for _ in range(30):
            state = kf.update(None)
        self.assertIsNotNone(state["id"])
        self.assertLess(state["y"] - last_y, 0.6)
        self.assertLess(state["speed"], 0.05)


class FallDetectorScenarioTests(unittest.TestCase):
    def _run_ramp(self, detector: MultiConditionFallDetector, segments, dt: float = 0.09):
        """segments: list of (duration_sec, z_top_start, z_top_end, cz_start, cz_end, speed, x, y)"""
        results = []
        t = 0.0
        for dur, z0, z1, cz0, cz1, spd, x, y in segments:
            n_frames = max(1, int(round(dur / dt)))
            for i in range(n_frames):
                frac = i / max(1, n_frames - 1) if n_frames > 1 else 1.0
                z_top = z0 + (z1 - z0) * frac
                cz = cz0 + (cz1 - cz0) * frac
                pc = _make_person_pc(x, y, z_top, z_span=min(0.55, max(0.15, z_top * 0.4)))
                info = {"id": 0, "x": x, "y": y, "z": cz, "speed": spd, "is_moving": spd > 0.15}
                res = detector.update(t, info, world_pc=pc)
                results.append((t, res))
                t += dt
        return results

    def test_fast_fall_confirmed_under_5_seconds_and_recovers(self):
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
        # Stand 2.0s -> sudden 0.7s fall -> immobile on floor 4.0s -> stand back up 2.5s
        segments = [
            (2.0, 1.65, 1.65, 1.15, 1.15, 0.05, 0.0, 1.5),
            (0.7, 1.65, 0.35, 1.15, 0.22, 1.20, 0.0, 1.5),
            (4.0, 0.35, 0.35, 0.22, 0.22, 0.04, 0.0, 1.5),
            (2.5, 1.55, 1.55, 1.10, 1.10, 0.10, 0.0, 1.5),
        ]
        results = self._run_ramp(det, segments)
        fall_start_t = 2.0
        confirmed = [(t, r) for t, r in results if r.state == "FALL_CONFIRMED"]
        self.assertTrue(confirmed, "Fast fall was not confirmed")
        first_confirm_t, first_res = confirmed[0]
        self.assertEqual(first_res.fall_type, "FAST_FALL")
        self.assertEqual(first_res.status_level, "EMERGENCY")
        self.assertEqual(first_res.posture, "FALLEN")
        self.assertLessEqual(first_confirm_t - fall_start_t, 5.0, "Fall detection must complete within 5s")
        # After standing back up, detector should return to NORMAL
        self.assertEqual(results[-1][1].state, "NORMAL")
        self.assertEqual(results[-1][1].posture, "STANDING")

    def test_slow_fall_confirmed(self):
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
        # Standing -> smooth wall-slide descent over 3.0s (~0.41 m/s) -> immobile on floor 4.0s
        segments = [
            (2.0, 1.62, 1.62, 1.12, 1.12, 0.05, 0.1, 1.4),
            (3.0, 1.62, 0.38, 1.12, 0.25, 0.22, 0.1, 1.4),
            (4.0, 0.38, 0.38, 0.25, 0.25, 0.03, 0.1, 1.4),
        ]
        results = self._run_ramp(det, segments)
        confirmed = [r for _, r in results if r.state == "FALL_CONFIRMED"]
        self.assertTrue(confirmed, "Slow fall was not confirmed")
        self.assertEqual(confirmed[0].fall_type, "SLOW_FALL")
        self.assertEqual(confirmed[0].status_level, "EMERGENCY")

    def test_daily_sitting_on_chair_no_false_alarm(self):
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
        segments = [
            (2.0, 1.65, 1.65, 1.15, 1.15, 0.08, 0.0, 1.5),
            (1.2, 1.65, 1.08, 1.15, 0.78, 0.35, 0.0, 1.5),
            (8.0, 1.08, 1.08, 0.78, 0.78, 0.03, 0.0, 1.5),
        ]
        results = self._run_ramp(det, segments)
        self.assertFalse(any(r.state != "NORMAL" for _, r in results))
        self.assertEqual(results[-1][1].posture, "SITTING")

    def test_picking_up_item_from_floor_no_emergency(self):
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
        # Bend down quickly for 1.5s then stand right back up
        segments = [
            (2.0, 1.65, 1.65, 1.15, 1.15, 0.06, 0.0, 1.5),
            (0.6, 1.65, 0.58, 1.15, 0.40, 0.80, 0.0, 1.5),
            (1.2, 0.58, 0.58, 0.40, 0.40, 0.10, 0.0, 1.5),
            (0.6, 0.58, 1.62, 0.40, 1.12, 0.60, 0.0, 1.5),
            (3.0, 1.62, 1.62, 1.12, 1.12, 0.05, 0.0, 1.5),
        ]
        results = self._run_ramp(det, segments)
        self.assertFalse(any(r.state == "FALL_CONFIRMED" for _, r in results))
        self.assertEqual(results[-1][1].state, "NORMAL")

    def test_slow_lying_in_bed_rest_zone_no_false_alarm(self):
        bed_zone = [{"x_min": -1.5, "x_max": -0.3, "y_min": 0.5, "y_max": 2.5}]
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0, rest_zones=bed_zone))
        segments = [
            (2.0, 1.60, 1.60, 1.10, 1.10, 0.05, -0.8, 1.5),
            (2.8, 1.60, 0.48, 1.10, 0.35, 0.22, -0.8, 1.5),
            (5.0, 0.48, 0.48, 0.35, 0.35, 0.02, -0.8, 1.5),
        ]
        results = self._run_ramp(det, segments)
        self.assertFalse(any(r.state == "FALL_CONFIRMED" for _, r in results))
        self.assertEqual(results[-1][1].posture, "LYING")

    def test_real_captured_csv_produces_zero_false_falls(self):
        csv_path = REPO_ROOT / "experiment_logs" / "radar_wall_2m_20261223_204628.csv"
        if not csv_path.is_file():
            self.skipTest("No real radar CSV capture present")
        tf = SensorCoordinateTransform(sensor_height_m=1.0, sensor_tilt_deg=0.0)
        det = MultiConditionFallDetector(FallConfig(confirm_immobility_sec=3.0))
        t = 0.0
        false_falls = 0
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                w = tf.sensor_to_world_xyz((
                    float(row["track_x"]),
                    float(row["track_y"]),
                    float(row["track_z"]),
                ))
                info = {
                    "id": 0,
                    "x": w[0],
                    "y": w[1],
                    "z": w[2],
                    "speed": float(row["speed"]),
                }
                res = det.update(t, info, world_pc=None)
                if res.state == "FALL_CONFIRMED":
                    false_falls += 1
                t += 1.35
        self.assertEqual(false_falls, 0, "Real normal capture must not trigger false fall alerts")


class FallAPIIntegrationTests(unittest.TestCase):
    def setUp(self):
        clear_realtime_streams()
        self.addCleanup(clear_realtime_streams)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        db_path = str(Path(self.tmpdir.name) / "fall_test.db")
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

    def test_realtime_stream_carries_fall_payload_and_event_persists(self):
        rt_packet = {
            "packet_type": "REALTIME_UI_STREAM",
            "subject_id": 1,
            "source_id": "radar-1",
            "timestamp": "2026-12-23 20:55:00",
            "status": "EMERGENCY",
            "action": "FALLEN",
            "position": {"id": 0, "x": 0.1, "y": 1.4, "z": 0.25, "speed": 0.02, "range_bin": 16, "is_moving": False},
            "vital": {"breath_rate": 16.0, "heart_rate": 72.0, "breath_deviation": 0.04},
            "fall": {
                "state": "FALL_CONFIRMED",
                "fall_type": "FAST_FALL",
                "posture": "FALLEN",
                "height_top_m": 0.35,
                "centroid_z_m": 0.25,
                "baseline_height_m": 1.62,
                "height_drop_m": 1.27,
                "vertical_speed_mps": 1.15,
                "immobility_sec": 3.1,
                "confidence": 0.94,
                "reason": "낙상 확정 (일반): 1.62m→0.35m + 바닥 무동작 3.1초",
            },
            "valid_point_count": 8,
            "point_cloud": [[0.1, 1.4, 0.30]],
        }
        r = self.client.post("/api/v1/realtime-stream", json=rt_packet)
        self.assertEqual(r.status_code, 200)
        g = self.client.get("/api/v1/realtime-stream", params={"subject_id": 1}).json()
        self.assertEqual(g["frame"]["fall"]["state"], "FALL_CONFIRMED")
        self.assertEqual(g["frame"]["fall"]["height_top_m"], 0.35)

        ev = {
            "packet_type": "DETAILED_EVENT_LOG",
            "subject_id": 1,
            "source_id": "radar-1",
            "message_id": "fall-001",
            "timestamp": "2026-12-23 20:55:00",
            "status_level": "EMERGENCY",
            "event_type": "FALL_DETECTED",
            "duration_sec": 3.1,
            "breath_rate": 16.0,
            "heart_rate": 72.0,
            "breath_deviation": 0.04,
            "location": {"x": 0.1, "y": 1.4, "z": 0.25},
        }
        ev_res = self.client.post("/api/v1/vital-events", json=ev)
        self.assertEqual(ev_res.status_code, 201)
        recent = self.client.get("/api/v1/recent-events", params={"subject_id": 1}).json()
        self.assertEqual(recent[0]["event_type"], "FALL_DETECTED")


if __name__ == "__main__":
    unittest.main()
