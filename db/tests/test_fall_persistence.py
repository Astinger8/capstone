"""Tests for post-fall floor stillness persistence (0-point occlusion) and caregiver fall-reset API."""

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

from my_radar_extractor import AdvancedVitalProcessor
from vital_api import app, clear_realtime_streams


def _make_sensor_pc(x: float, y: float, z_s_top: float, z_span: float = 0.50, n: int = 10) -> np.ndarray:
    """Create sensor-local point cloud [x, y, z_s, doppler, snr]."""
    zs = np.linspace(z_s_top - z_span, z_s_top, n)
    return np.column_stack([
        np.full(n, x),
        np.full(n, y),
        zs,
        np.zeros(n),
        np.full(n, 15.0),
    ])


class FallPersistenceOnFloorTests(unittest.TestCase):
    def test_fallen_person_stays_fallen_with_zero_points_and_coasting_ti_track(self):
        """Reproduces real hardware bug: person falls to floor -> 0 dynamic points while TI track coasts high."""
        proc = AdvancedVitalProcessor(
            fs=1.0 / 0.09,
            sensor_height_m=1.0,
            sensor_tilt_deg=0.0,
            cfg_sensor_height_m=2.0,
            cfg_sensor_tilt_deg=15.0,
            fall_confirm_sec=3.0,
        )
        dt = 0.09
        t = 0.0

        # 1) Stand for 2.0s (world z_top ~ 1.55m -> sensor z_s_top ~ +0.55m)
        for _ in range(22):
            raw_pc = _make_sensor_pc(0.0, 1.2, 0.55, z_span=0.50, n=10)
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt
        self.assertEqual(res.state, "NORMAL")

        # 2) Rapid drop over 0.54s toward floor (world z_top: 1.55 -> 0.45m)
        for z_s_top in (0.20, -0.15, -0.40, -0.55, -0.58, -0.60):
            raw_pc = _make_sensor_pc(0.0, 1.2, z_s_top, z_span=0.25, n=8)
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt

        # 3) Person now lies COMPLETELY STILL on the floor for 15 full seconds (166 frames)
        fake_ti_upright_track = np.array([[0, 0.0, 1.2, 2.0, 0.0, 0.0, 0.0]])
        states_on_floor = []
        for idx in range(166):
            if idx % 20 == 10:
                raw_pc = np.array([[0.05, 1.1, 0.25, 0.0, 10.0], [0.08, 1.1, 0.28, 0.0, 10.0]])
            else:
                raw_pc = np.empty((0, 5))

            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc, ti_track_data=fake_ti_upright_track)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            if res.fallen_position is not None and (info["id"] is None or len(live_pc) < 3):
                fx, fy, fz = res.fallen_position
                info = {**info, "id": 0, "x": fx, "y": fy, "z": fz}
            states_on_floor.append((t, res.state, res.posture, info["id"]))
            t += dt

        confirmed_indices = [i for i, (_, st, _, _) in enumerate(states_on_floor) if st == "FALL_CONFIRMED"]
        self.assertTrue(confirmed_indices, "Fall was never confirmed while motionless on floor")
        first_conf_idx = confirmed_indices[0]
        for _, st, posture, tid in states_on_floor[first_conf_idx:]:
            self.assertEqual(st, "FALL_CONFIRMED", "Fallen state prematurely stood back up while lying on floor!")
            self.assertEqual(posture, "FALLEN")
            self.assertEqual(tid, 0, "Target ID dropped out while person lay on floor!")

        # 4) Finally person physically stands back up (10 real upright points at world z_top=1.55m for 2.0s)
        for _ in range(25):
            raw_pc = _make_sensor_pc(0.0, 1.2, 0.55, z_span=0.50, n=10)
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt
        self.assertEqual(res.state, "NORMAL")
        self.assertEqual(res.posture, "STANDING")

    def test_horizontal_desk_radar_beam_occlusion_fall_confirms_and_holds(self):
        """Horizontal 1.0m radar loses returns below ~0.82m as person drops onto floor."""
        proc = AdvancedVitalProcessor(
            fs=1.0 / 0.09,
            sensor_height_m=1.0,
            sensor_tilt_deg=0.0,
            fall_confirm_sec=3.0,
        )
        dt = 0.09
        t = 0.0
        for _ in range(20):
            raw_pc = _make_sensor_pc(0.05, 1.0, 0.32, z_span=0.35, n=10)
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt
        for z_s in (0.15, 0.02, -0.08, -0.15, -0.16):
            raw_pc = _make_sensor_pc(0.05, 1.0, z_s, z_span=0.20, n=8)
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(raw_pc)
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt
        for _ in range(70):
            _, live_pc, _, info, _ = proc.process_point_cloud_and_track(np.empty((0, 5)))
            res = proc.evaluate_fall(info, live_pc, now_sec=t)
            t += dt
        self.assertEqual(res.state, "FALL_CONFIRMED")
        self.assertEqual(res.posture, "FALLEN")


class FallResetAPITests(unittest.TestCase):
    def setUp(self):
        clear_realtime_streams()
        self.addCleanup(clear_realtime_streams)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        db_path = str(Path(self.tmpdir.name) / "fall_reset_test.db")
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

    def test_fall_reset_roundtrip(self):
        rst = self.client.post("/api/v1/fall-reset", params={"subject_id": 1}).json()
        self.assertTrue(rst["reset"])
        self.assertEqual(rst["reset_seq"], 1)

        rt = self.client.post(
            "/api/v1/realtime-stream",
            json={
                "packet_type": "REALTIME_UI_STREAM",
                "subject_id": 1,
                "timestamp": "2026-12-23 21:10:02",
                "status": "NORMAL",
            },
        ).json()
        self.assertEqual(rt["reset_seq"], 1)


if __name__ == "__main__":
    unittest.main()
