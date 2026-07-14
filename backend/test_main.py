"""
Project Saraswati — Backend Tests
Tests for room lifecycle, consent, enrollment, WebSocket, and audit endpoints.
"""
import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


class TestHealth:
    def test_health(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "rooms" in data


class TestRoomLifecycle:
    def test_create_room(self):
        r = client.post("/rooms", json={"presenter_name": "Test", "source_language": "kn"})
        assert r.status_code == 200
        data = r.json()
        assert "room_id" in data
        assert "access_token" in data
        return data["room_id"]

    def test_get_room(self):
        room_id = self.test_create_room()
        r = client.get(f"/rooms/{room_id}")
        assert r.status_code == 200
        data = r.json()
        assert data["presenter"] == "Test"
        assert data["source_lang"] == "kn"
        assert data["consent"] is False

    def test_room_not_found(self):
        r = client.get("/rooms/nonexistent")
        assert r.status_code == 404


class TestConsent:
    def test_consent_flow(self):
        r = client.post("/rooms", json={"presenter_name": "Consent Test"})
        room_id = r.json()["room_id"]

        # Set consent
        r = client.post(f"/rooms/{room_id}/consent", json={"consent_given": True})
        assert r.status_code == 200

        # Verify consent stored
        r = client.get(f"/rooms/{room_id}")
        assert r.json()["consent"] is True


class TestEnrollment:
    def test_enrollment_requires_consent(self):
        r = client.post("/rooms", json={"presenter_name": "Enroll Test"})
        room_id = r.json()["room_id"]

        import base64, numpy as np
        data = base64.b64encode(np.zeros(16000, dtype=np.float32).tobytes()).decode()
        # Try enrolling without consent
        r = client.post(f"/rooms/{room_id}/enroll", json={"data": data})
        assert r.status_code == 403

    def test_enrollment_with_consent(self):
        r = client.post("/rooms", json={"presenter_name": "Enroll Test"})
        room_id = r.json()["room_id"]
        client.post(f"/rooms/{room_id}/consent", json={"consent_given": True})

        import base64, numpy as np
        data = base64.b64encode(np.zeros(16000, dtype=np.float32).tobytes()).decode()
        r = client.post(f"/rooms/{room_id}/enroll", json={"data": data})
        assert r.status_code == 200
        assert r.json()["embedding_dim"] == 256


class TestAudience:
    def test_join_room(self):
        r = client.post("/rooms", json={"presenter_name": "Join Test"})
        room_id = r.json()["room_id"]

        r = client.post(f"/rooms/{room_id}/join", json={"audience_name": "Listener", "target_language": "en"})
        assert r.status_code == 200

        # Check audience count
        r = client.get(f"/rooms/{room_id}")
        assert r.json()["audience_count"] == 1
        assert r.json()["audience_by_lang"]["en"] == 1


class TestGlossary:
    def test_add_glossary(self):
        r = client.post("/rooms", json={"presenter_name": "Gloss Test"})
        room_id = r.json()["room_id"]

        r = client.post(f"/rooms/{room_id}/glossary", json={"source_term": "ಬೆಂಗಳೂರು", "target_term": "Bengaluru", "target_language": "en"})
        assert r.status_code == 200
        assert r.json()["count"] == 1

        r = client.get(f"/rooms/{room_id}/glossary")
        assert len(r.json()) == 1


class TestAudit:
    def test_audit_log(self):
        r = client.post("/rooms", json={"presenter_name": "Audit Test"})
        room_id = r.json()["room_id"]
        client.post(f"/rooms/{room_id}/consent", json={"consent_given": True})

        r = client.get(f"/audit/{room_id}")
        assert r.status_code == 200
        events = r.json()
        assert len(events) >= 2  # room_created + consent_recorded
        event_types = [e["event"] for e in events]
        assert "room_created" in event_types
        assert "consent_recorded" in event_types


class TestRoomDeletion:
    def test_delete_room(self):
        r = client.post("/rooms", json={"presenter_name": "Delete Test"})
        room_id = r.json()["room_id"]

        r = client.delete(f"/rooms/{room_id}")
        assert r.status_code == 200

        r = client.get(f"/rooms/{room_id}")
        assert r.status_code == 404
