"""Tests for custom house/room layout manager and integration with fall_detector & multi_radar_fusion."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

CAPSTONE_ROOT = Path(__file__).resolve().parents[2]
if str(CAPSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(CAPSTONE_ROOT))

from fall_detector import MultiConditionFallDetector
from multi_radar_fusion import MultiRadarFusionEngine, load_radar_calibration
from room_layout_manager import (
    RoomLayout,
    RoomLayoutStore,
    classify_room_location,
    create_studio_app,
    get_builtin_templates,
    layout_to_fall_config,
    layout_to_radar_configs,
    point_in_polygon,
    polygon_area_m2,
)


def _make_cluster(cx: float, cy: float, z_top: float, z_bot: float, count: int = 12) -> np.ndarray:
    rng = np.random.default_rng(42)
    xs = rng.normal(cx, 0.08, count)
    ys = rng.normal(cy, 0.08, count)
    zs = np.linspace(z_bot, z_top, count)
    return np.column_stack([xs, ys, zs, np.zeros(count), np.full(count, 18.0)])


class RoomLayoutGeometryAndConversionTests(unittest.TestCase):
    def test_builtin_templates_validate_and_compute_areas(self):
        templates = get_builtin_templates()
        self.assertGreaterEqual(len(templates), 5)
        by_id = {t["template_id"]: t["layout"] for t in templates}

        # L-shape: 6.4*5.4 - 3.0*2.7 = 34.56 - 8.10 = 26.46 m^2
        l_layout = RoomLayout.from_dict(by_id["l_shape_kr"])
        self.assertAlmostEqual(polygon_area_m2(l_layout.polygon), 26.46, places=2)
        self.assertTrue(point_in_polygon(1.0, 1.0, l_layout.polygon))
        self.assertTrue(point_in_polygon(5.0, 4.5, l_layout.polygon))
        # Carved-out bottom-left quadrant outside the ㄱ-shape
        self.assertFalse(point_in_polygon(1.0, 4.5, l_layout.polygon))

    def test_bed_rest_zone_auto_suppresses_lying_false_alarm_while_floor_fall_confirms(self):
        l_tpl = next(t["layout"] for t in get_builtin_templates() if t["template_id"] == "l_shape_kr")
        layout = RoomLayout.from_dict(l_tpl)

        # Bed is at x=[0.30..2.30], y=[0.35..1.75]
        bed_loc = classify_room_location(layout, 1.2, 1.0)
        self.assertEqual(bed_loc["zone_type"], "rest")
        self.assertTrue(bed_loc["suppress_lying_false_alarm"])

        floor_loc = classify_room_location(layout, 4.2, 2.2)
        self.assertEqual(floor_loc["zone_type"], "floor")
        self.assertFalse(floor_loc["suppress_lying_false_alarm"])

        bath_loc = classify_room_location(layout, 5.5, 0.7)
        self.assertEqual(bath_loc["zone_type"], "bathroom_audio")
        self.assertTrue(bath_loc["audio_sensor"])

        # 1) Slowly lying down inside the bed rest_zone -> MUST NOT trigger fall alarm
        fall_cfg = layout_to_fall_config(layout, confirm_immobility_sec=2.0)
        detector = MultiConditionFallDetector(fall_cfg)
        t = 100.0
        for step in range(25):  # standing next to / on bed
            pc = _make_cluster(1.2, 1.0, 1.65, 0.85)
            detector.update(t, {"id": 0, "x": 1.2, "y": 1.0, "z": 1.2, "speed": 0.05}, world_pc=pc)
            t += 0.1
        for step in range(25):  # gently lying down on bed over 2.5s
            top = 1.65 - (1.10 * step / 24.0)
            pc = _make_cluster(1.2, 1.0, top, max(0.35, top - 0.35))
            res = detector.update(t, {"id": 0, "x": 1.2, "y": 1.0, "z": top * 0.7, "speed": 0.08}, world_pc=pc)
            t += 0.1
        for step in range(30):  # resting quietly on bed for 3s
            pc = _make_cluster(1.2, 1.0, 0.55, 0.35)
            res = detector.update(t, {"id": 0, "x": 1.2, "y": 1.0, "z": 0.45, "speed": 0.02}, world_pc=pc)
            t += 0.1
        self.assertEqual(res.state, "NORMAL")
        self.assertEqual(res.status_level, "NORMAL")

        # 2) Fast fall on open floor outside rest_zones -> MUST confirm EMERGENCY
        detector2 = MultiConditionFallDetector(fall_cfg)
        t = 200.0
        for step in range(25):
            pc = _make_cluster(4.2, 2.2, 1.68, 0.90)
            detector2.update(t, {"id": 0, "x": 4.2, "y": 2.2, "z": 1.25, "speed": 0.12}, world_pc=pc)
            t += 0.1
        for step in range(6):  # abrupt drop to floor
            top = 1.68 - (1.30 * (step + 1) / 6.0)
            pc = _make_cluster(4.2, 2.2, top, max(0.10, top - 0.28))
            detector2.update(t, {"id": 0, "x": 4.2, "y": 2.2, "z": top * 0.6, "speed": 0.35}, world_pc=pc)
            t += 0.1
        for step in range(30):  # motionless on floor for 3s (> confirm_immobility_sec=2.0)
            pc = _make_cluster(4.2, 2.2, 0.35, 0.12)
            res2 = detector2.update(t, {"id": 0, "x": 4.2, "y": 2.2, "z": 0.22, "speed": 0.02}, world_pc=pc)
            t += 0.1
        self.assertEqual(res2.state, "FALL_CONFIRMED")
        self.assertEqual(res2.status_level, "EMERGENCY")

    def test_radar_configs_plug_into_fusion_engine_and_calibration_json(self):
        l_tpl = next(t["layout"] for t in get_builtin_templates() if t["template_id"] == "l_shape_kr")
        layout = RoomLayout.from_dict(l_tpl)
        configs = layout_to_radar_configs(layout)
        self.assertEqual(len(configs), 2)

        # Directly instantiate MultiRadarFusionEngine with layout-derived configs and rest_zones
        fall_cfg = layout_to_fall_config(layout)
        engine = MultiRadarFusionEngine(configs, rest_zones=fall_cfg.rest_zones)
        self.assertEqual(len(engine.sensors), 2)
        self.assertEqual(len(engine.fall_detector.cfg.rest_zones), 2)  # bed + sofa

        with tempfile.TemporaryDirectory() as tmp:
            store = RoomLayoutStore(tmp)
            calib_file = Path(tmp) / "radar_calibration.json"
            store.save_layout(layout.to_dict(), export_calibration_path=calib_file)
            loaded_cfgs = load_radar_calibration(calib_file)
            self.assertEqual(len(loaded_cfgs), 2)
            self.assertAlmostEqual(loaded_cfgs[0].yaw_deg, configs[0].yaw_deg, places=2)
            self.assertAlmostEqual(loaded_cfgs[1].offset_xy[0], configs[1].offset_xy[0], places=2)


class RoomLayoutStudioAPITests(unittest.TestCase):
    def test_studio_api_crud_and_html_serving(self):
        with tempfile.TemporaryDirectory() as tmp:
            app = create_studio_app(tmp)
            client = TestClient(app)

            # Serves HTML studio cleanly
            r_html = client.get("/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("가구별 맞춤형 2D/3D 공간 배치 스튜디오", r_html.text)

            # Templates endpoint
            r_tpl = client.get("/api/v1/room-templates")
            self.assertEqual(r_tpl.status_code, 200)
            templates = r_tpl.json()["templates"]
            self.assertGreaterEqual(len(templates), 5)

            # Save custom L-shape household layout
            custom_payload = dict(templates[1]["layout"])
            custom_payload["subject_id"] = 77
            custom_payload["subject_name"] = "테스트 독거어르신"
            r_put = client.put("/api/v1/room-layouts/CARE-077", json=custom_payload)
            self.assertEqual(r_put.status_code, 200)
            body = r_put.json()
            self.assertEqual(body["layout_id"], "CARE-077")
            self.assertEqual(len(body["fall_detector_config"]["rest_zones"]), 2)
            self.assertEqual(len(body["radar_calibration"]["radars"]), 2)

            # List & get
            r_list = client.get("/api/v1/room-layouts")
            self.assertEqual(r_list.status_code, 200)
            self.assertEqual(len(r_list.json()["layouts"]), 1)

            r_get = client.get("/api/v1/room-layouts/CARE-077")
            self.assertEqual(r_get.status_code, 200)
            self.assertEqual(r_get.json()["subject_name"], "테스트 독거어르신")

            # Delete
            r_del = client.delete("/api/v1/room-layouts/CARE-077")
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(client.get("/api/v1/room-layouts/CARE-077").status_code, 404)

    def test_unified_vital_api_mounts_studio_and_bumps_layout_seq_for_live_radar(self):
        import os
        db_dir = CAPSTONE_ROOT / "db"
        if str(db_dir) not in sys.path:
            sys.path.insert(0, str(db_dir))
        import vital_api

        with tempfile.TemporaryDirectory() as tmp:
            old_dir = os.environ.get("VITAL_ROOM_LAYOUT_DIR")
            os.environ["VITAL_ROOM_LAYOUT_DIR"] = tmp
            vital_api.clear_realtime_streams()
            try:
                client = TestClient(vital_api.app)

                # Dashboard & Studio routes both served from unified vital_api
                r_dash = client.get("/")
                self.assertEqual(r_dash.status_code, 200)
                self.assertIn("editRoomButton", r_dash.text)
                self.assertIn("syncRoomLayoutsFromBackend", r_dash.text)

                r_studio = client.get("/studio")
                self.assertEqual(r_studio.status_code, 200)
                self.assertIn("btnBackDashboard", r_studio.text)

                # Initial realtime stream returns layout_seq == 0
                stream_pkt = {
                    "packet_type": "REALTIME_UI_STREAM",
                    "subject_id": 1,
                    "source_id": "radar-1",
                    "timestamp": "2026-12-31T17:00:00+09:00",
                    "status": "NORMAL",
                    "action": "STANDING",
                    "position": {"id": 0, "x": 1.0, "y": 1.5, "z": 1.1, "speed": 0.0, "is_moving": False},
                    "vital": {"breath_rate": 16.0, "heart_rate": 70.0, "breath_deviation": 0.05},
                    "valid_point_count": 5,
                    "point_cloud": [[1.0, 1.5, 1.1]],
                }
                ack0 = client.post("/api/v1/realtime-stream", json=stream_pkt)
                self.assertEqual(ack0.status_code, 200)
                self.assertEqual(ack0.json()["layout_seq"], 0)

                # Save custom L-shape layout for subject 1 -> bumps layout_seq to 1
                l_tpl = dict(next(t["layout"] for t in get_builtin_templates() if t["template_id"] == "l_shape_kr"))
                l_tpl["subject_id"] = 1
                l_tpl["subject_name"] = "김복순 어르신"
                r_put = client.put("/api/v1/room-layouts/CARE-001", json=l_tpl)
                self.assertEqual(r_put.status_code, 200)

                # Subject lookup returns rest_zones for live radar hot-reload
                r_sub = client.get("/api/v1/subjects/1/room-layout")
                self.assertEqual(r_sub.status_code, 200)
                self.assertEqual(len(r_sub.json()["fall_detector_config"]["rest_zones"]), 2)

                ack1 = client.post("/api/v1/realtime-stream", json=stream_pkt)
                self.assertEqual(ack1.status_code, 200)
                self.assertEqual(ack1.json()["layout_seq"], 1)
            finally:
                vital_api.clear_realtime_streams()
                if old_dir is None:
                    os.environ.pop("VITAL_ROOM_LAYOUT_DIR", None)
                else:
                    os.environ["VITAL_ROOM_LAYOUT_DIR"] = old_dir


if __name__ == "__main__":
    unittest.main()
