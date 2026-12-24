"""
Tests for backend/local_buffer.py
==================================
"""

import time

import numpy as np
import pytest

from backend.local_buffer import LocalBuffer


@pytest.fixture
def buffer(tmp_path):
    """Create a fresh LocalBuffer with a temp SQLite database."""
    db_path = tmp_path / "test_buffer.db"
    return LocalBuffer(db_path=db_path)


class TestLocalBuffer:
    def test_insert_and_retrieve(self, buffer):
        data = {
            "lat": 28.6139,
            "lon": 77.2090,
            "ndvi_mean": 0.65,
            "ndvi_min": 0.3,
            "ndvi_max": 0.9,
            "soil_moisture": 42.5,
            "soil_ph": 6.8,
            "timestamp": time.time(),
        }
        row_id = buffer.insert_reading(data)
        assert row_id >= 1

        all_readings = buffer.get_all_readings()
        assert len(all_readings) == 1
        assert all_readings[0]["lat"] == pytest.approx(28.6139)

    def test_unsynced_returns_pending(self, buffer):
        buffer.insert_reading({"lat": 0, "lon": 0, "timestamp": time.time()})
        buffer.insert_reading({"lat": 1, "lon": 1, "timestamp": time.time()})

        unsynced = buffer.get_unsynced()
        assert len(unsynced) == 2

    def test_mark_synced(self, buffer):
        buffer.insert_reading({"lat": 0, "lon": 0, "timestamp": time.time()})
        buffer.insert_reading({"lat": 1, "lon": 1, "timestamp": time.time()})

        unsynced = buffer.get_unsynced()
        buffer.mark_synced([r["id"] for r in unsynced])

        assert buffer.pending_count == 0
        assert len(buffer.get_unsynced()) == 0

    def test_pending_count(self, buffer):
        assert buffer.pending_count == 0
        buffer.insert_reading({"lat": 0, "lon": 0, "timestamp": time.time()})
        assert buffer.pending_count == 1

    def test_stress_zones_serialised_as_json(self, buffer):
        data = {
            "lat": 10.0,
            "lon": 20.0,
            "timestamp": time.time(),
            "stress_zones": [{"label": "severe_stress", "area_pixels": 500}],
        }
        buffer.insert_reading(data)
        rows = buffer.get_all_readings()
        assert '"severe_stress"' in rows[0]["stress_zones"]


class TestSyncWorker:
    def test_buffered_rows_reach_api_and_create_alerts(self, buffer, monkeypatch):
        """The worker's real request must be accepted, stored in full, and raise an alert."""
        import requests
        from fastapi.testclient import TestClient
        from sqlmodel import Session, SQLModel, create_engine
        from sqlmodel.pool import StaticPool

        from backend.database import get_session
        from backend.local_buffer import SyncWorker
        from backend.main import API_KEY, app
        from vision.classify import detect_stress_zones

        engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        SQLModel.metadata.create_all(engine)

        def memory_session():
            with Session(engine) as session:
                yield session

        monkeypatch.setitem(app.dependency_overrides, get_session, memory_session)
        monkeypatch.setenv("NDVI_API_KEY", API_KEY)
        # a real detection, so the zone label is the one the drone actually sends
        zone = detect_stress_zones(np.full((60, 60), 0.05, dtype=np.float32))[0]
        buffer.insert_reading(
            {
                "lat": 29.0,
                "lon": 76.0,
                "ndvi_mean": 0.05,
                "stress_zones": [
                    {
                        "label": zone.label,
                        "area_pixels": zone.area_pixels,
                        "mean_ndvi": zone.mean_ndvi,
                    }
                ],
                "frame_path": "frames/a.png",
                "timestamp": 1.0,
            }
        )
        buffer.insert_reading({"lat": 29.0, "lon": 76.1, "soil_moisture": 30.0, "timestamp": 2.0})
        worker = SyncWorker(buffer)
        codes = []

        with TestClient(app) as client:

            def post(url, json, timeout, headers):
                response = client.post(url, json=json, headers=headers)
                codes.append(response.status_code)
                return response

            monkeypatch.setattr(requests, "post", post)
            # run exactly one pass of the loop
            monkeypatch.setattr("time.sleep", lambda _: setattr(worker, "_running", False))
            worker._running = True
            worker._loop()
            alerts = client.get("/api/alerts").json()
            readings = client.get("/api/readings").json()

        assert codes == [201]
        assert buffer.pending_count == 0
        assert [(a["severity"], a["lat"]) for a in alerts] == [("severe", 29.0)]
        assert sorted(r["frame_url"] or "" for r in readings) == ["", "frames/a.png"]
