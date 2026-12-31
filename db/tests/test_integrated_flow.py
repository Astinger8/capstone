"""End-to-end integration tests for SQLite fallback, dashboard serving, and radar payloads."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from vital_api import app, clear_realtime_streams


class IntegratedFlowTests(unittest.TestCase):
    def setUp(self):
        clear_realtime_streams()
        self.addCleanup(clear_realtime_streams)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        db_path = str(Path(self.tmpdir.name) / "test_capstone.db")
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

    def test_dashboard_and_health_endpoints(self):
        dash = self.client.get("/")
        self.assertEqual(dash.status_code, 200)
        self.assertIn("후점핑", dash.text)

        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["db_backend"], "sqlite")
        self.assertTrue(body["db_ok"])
        self.assertTrue(body["dashboard_available"])

    def test_sqlite_end_to_end_event_summary_dedup_and_reports(self):
        subjects = self.client.get("/api/v1/care-subjects")
        self.assertEqual(subjects.status_code, 200)
        self.assertGreaterEqual(len(subjects.json()), 1)

        event = {
            "packet_type": "DETAILED_EVENT_LOG",
            "subject_id": 1,
            "source_id": "radar-1",
            "message_id": "evt-001",
            "timestamp": "2026-12-23 19:50:00",
            "status_level": "EMERGENCY",
            "event_type": "APNEA_SUSPECTED",
            "duration_sec": 6.2,
            "breath_rate": 0.0,
            "heart_rate": 70.0,
            "breath_deviation": 0.004,
            "location": {"x": 0.1, "y": 1.5, "z": 0.05},
        }
        r1 = self.client.post("/api/v1/vital-events", json=event)
        self.assertEqual(r1.status_code, 201)
        # Idempotent replay returns same record_id
        r2 = self.client.post("/api/v1/vital-events", json=event)
        self.assertEqual(r2.status_code, 201)
        self.assertEqual(r1.json(), r2.json())
        # Conflicting replay returns 409
        r3 = self.client.post("/api/v1/vital-events", json={**event, "duration_sec": 9.9})
        self.assertEqual(r3.status_code, 409)

        recent = self.client.get("/api/v1/recent-events", params={"subject_id": 1})
        self.assertEqual(recent.status_code, 200)
        rows = recent.json()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_type"], "APNEA_SUSPECTED")

        summary = {
            "packet_type": "PERIODIC_SUMMARY_STATS",
            "subject_id": 1,
            "source_id": "radar-1",
            "message_id": "sum-001",
            "timestamp": "2026-12-23 19:51:00",
            "status_level": "NORMAL",
            "period_seconds": 60,
            "avg_breath_rate": 15.2,
            "min_breath_rate": 14.0,
            "max_breath_rate": 16.5,
            "valid_sample_count": 42,
            "avg_heart_rate": 72.0,
            "active_time_sec": 60.0,
        }
        s1 = self.client.post("/api/v1/vital-summary", json=summary)
        self.assertEqual(s1.status_code, 201)

        rep = self.client.get("/api/v1/summary-report", params={"subject_id": 1, "report_date": "2026-12-24"})
        self.assertEqual(rep.status_code, 200)
        rep_body = rep.json()
        self.assertEqual(len(rep_body["daily"]), 14)
        self.assertEqual(rep_body["daily"][-1]["date"], "2026-12-23")
        self.assertEqual(rep_body["daily"][-1]["average_bpm"], 15.2)
        self.assertEqual(rep_body["daily"][-1]["emergency_log_count"], 1)


if __name__ == "__main__":
    unittest.main()
