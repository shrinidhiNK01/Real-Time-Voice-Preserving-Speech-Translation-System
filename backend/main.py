import os
import asyncio
import uuid
import json
import time
import base64
from typing import Dict, List, Optional
from datetime import datetime

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import redis
import sys
from pathlib import Path

# Add project root to sys.path so 'src' can be imported
sys.path.append(str(Path(__file__).parent.parent))

# ──────────────────────────────────────────────────────────────────────────────
# App setup
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Project Saraswati — Backend", version="0.1.0")

@app.on_event("startup")
async def startup_event():
    print("\n" + "="*60)
    print("🚀 Project Saraswati Backend is running!")
    print("👉 Health Check Endpoint: http://localhost:8000/health")
    print("="*60 + "\n")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Redis (optional – gracefully degrade if unavailable)
try:
    redis_client = redis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        db=0, decode_responses=True, socket_connect_timeout=2,
    )
    redis_client.ping()
    REDIS_OK = True
except Exception:
    redis_client = None
    REDIS_OK = False

# ──────────────────────────────────────────────────────────────────────────────
# In‑memory stores (will be replaced by PostgreSQL)
# ──────────────────────────────────────────────────────────────────────────────
rooms: Dict[str, dict] = {}
audit_log: List[dict] = []
active_ws: Dict[str, List[WebSocket]] = {}  # room_id -> list of connected WS

try:
    from src.pipeline.speaker_service import SpeakerService
    
    # Construct absolute path to the checkpoint so it works regardless of CWD
    project_root = Path(__file__).parent.parent
    ckpt_path = project_root / "checkpoints" / "speaker_encoder" / "speaker_encoder_best.pt"
    
    speaker_service = SpeakerService(str(ckpt_path))
    SPEAKER_SERVICE_OK = True
except Exception as e:
    print(f"Warning: SpeakerService could not be loaded: {e}")
    speaker_service = None
    SPEAKER_SERVICE_OK = False

# ──────────────────────────────────────────────────────────────────────────────
# Models
# ──────────────────────────────────────────────────────────────────────────────
class CreateRoomRequest(BaseModel):
    presenter_name: str = "Presenter"
    source_language: str = "kn"

class ConsentRequest(BaseModel):
    consent_given: bool

class EnrollmentChunk(BaseModel):
    data: str  # base64 PCM

class JoinRequest(BaseModel):
    audience_name: str = "Audience"
    target_language: str = "en"

class GlossaryEntry(BaseModel):
    source_term: str
    target_term: str
    target_language: str

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _audit(event: str, room_id: str, **extra):
    entry = {"ts": datetime.utcnow().isoformat(), "event": event, "room_id": room_id, **extra}
    audit_log.append(entry)
    if REDIS_OK:
        redis_client.rpush(f"audit:{room_id}", json.dumps(entry))

def _get_room(room_id: str) -> dict:
    if room_id not in rooms:
        raise HTTPException(status_code=404, detail="Room not found")
    return rooms[room_id]

# ──────────────────────────────────────────────────────────────────────────────
# Room lifecycle
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/rooms")
async def create_room(req: CreateRoomRequest):
    room_id = str(uuid.uuid4())
    token = str(uuid.uuid4())
    rooms[room_id] = {
        "id": room_id,
        "presenter": req.presenter_name,
        "source_lang": req.source_language,
        "consent": False,
        "enrolled": False,
        "is_live": False,
        "is_paused": False,
        "token": token,
        "audience": [],
        "glossary": [],
        "created_at": datetime.utcnow().isoformat(),
        "speaker_embedding": None,
    }
    _audit("room_created", room_id)
    return {"room_id": room_id, "access_token": token}

@app.post("/rooms/{room_id}/consent")
async def set_consent(room_id: str, body: ConsentRequest):
    room = _get_room(room_id)
    room["consent"] = body.consent_given
    _audit("consent_recorded", room_id, consent=body.consent_given)
    return {"ok": True}

@app.post("/rooms/{room_id}/enroll")
async def enroll_speaker(room_id: str, body: EnrollmentChunk):
    room = _get_room(room_id)
    if not room["consent"]:
        raise HTTPException(status_code=403, detail="Consent required before enrollment")
    
    import base64
    import numpy as np

    try:
        # Decode base64 PCM float32
        audio_bytes = base64.b64decode(body.data)
        waveform_array = np.frombuffer(audio_bytes, dtype=np.float32)

        if SPEAKER_SERVICE_OK and speaker_service is not None:
            embedding = speaker_service.extract_embedding_from_array(waveform_array)
            room["speaker_embedding"] = embedding.numpy()
            dim = embedding.shape[-1]
        else:
            room["speaker_embedding"] = "[mock_embedding_vector]"
            dim = 256
            
        room["enrolled"] = True
        _audit("speaker_enrolled", room_id)
        return {"ok": True, "embedding_dim": dim}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {e}")

@app.post("/rooms/{room_id}/join")
async def join_room(room_id: str, body: JoinRequest):
    room = _get_room(room_id)
    room["audience"].append({"name": body.audience_name, "lang": body.target_language, "joined_at": datetime.utcnow().isoformat()})
    _audit("audience_joined", room_id, lang=body.target_language)
    return {"ok": True, "source_language": room["source_lang"]}

@app.get("/rooms/{room_id}")
async def get_room(room_id: str):
    room = _get_room(room_id)
    # Don't expose speaker embedding to audience
    safe = {k: v for k, v in room.items() if k != "speaker_embedding"}
    safe["audience_count"] = len(room["audience"])
    lang_counts = {}
    for a in room["audience"]:
        lang_counts[a["lang"]] = lang_counts.get(a["lang"], 0) + 1
    safe["audience_by_lang"] = lang_counts
    return safe

@app.post("/rooms/{room_id}/live")
async def toggle_live(room_id: str):
    room = _get_room(room_id)
    room["is_live"] = not room["is_live"]
    _audit("live_toggled", room_id, is_live=room["is_live"])
    return {"is_live": room["is_live"]}

@app.delete("/rooms/{room_id}")
async def delete_room(room_id: str):
    _get_room(room_id)
    _audit("room_deleted", room_id)
    del rooms[room_id]
    return {"ok": True}

# ──────────────────────────────────────────────────────────────────────────────
# Glossary
# ──────────────────────────────────────────────────────────────────────────────
@app.post("/rooms/{room_id}/glossary")
async def add_glossary(room_id: str, entry: GlossaryEntry):
    room = _get_room(room_id)
    room["glossary"].append(entry.dict())
    return {"ok": True, "count": len(room["glossary"])}

@app.get("/rooms/{room_id}/glossary")
async def get_glossary(room_id: str):
    return _get_room(room_id)["glossary"]

# ──────────────────────────────────────────────────────────────────────────────
# Audit
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/audit/{room_id}")
async def get_audit(room_id: str):
    return [e for e in audit_log if e["room_id"] == room_id]

# ──────────────────────────────────────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "redis": REDIS_OK, "rooms": len(rooms), "ts": datetime.utcnow().isoformat()}

# ──────────────────────────────────────────────────────────────────────────────
# WebSocket — caption & control channel
# ──────────────────────────────────────────────────────────────────────────────
@app.websocket("/ws/{room_id}")
async def ws_handler(websocket: WebSocket, room_id: str):
    await websocket.accept()
    if room_id not in rooms:
        await websocket.send_json({"error": "room_not_found"})
        await websocket.close()
        return

    if room_id not in active_ws:
        active_ws[room_id] = []
    active_ws[room_id].append(websocket)

    try:
        while True:
            # Send heartbeat + mock caption every second
            room = rooms.get(room_id)
            if not room:
                break
            lang_counts = {}
            for a in room["audience"]:
                lang_counts[a["lang"]] = lang_counts.get(a["lang"], 0) + 1

            await websocket.send_json({
                "type": "heartbeat",
                "status": "mock",
                "room_id": room_id,
                "is_live": room["is_live"],
                "audience_counts": lang_counts,
                "ts": time.time(),
            })
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass
    finally:
        if room_id in active_ws:
            active_ws[room_id] = [ws for ws in active_ws[room_id] if ws != websocket]


# ──────────────────────────────────────────────────────────────────────────────
# Live audio processing WebSocket
# ──────────────────────────────────────────────────────────────────────────────
try:
    from live_audio import get_or_create_handler, remove_handler, active_handlers
    LIVE_AUDIO_OK = True
except ImportError:
    LIVE_AUDIO_OK = False


@app.websocket("/ws/{room_id}/audio")
async def ws_live_audio(websocket: WebSocket, room_id: str):
    """
    WebSocket endpoint for live audio processing.
    Presenter sends audio frames, receives captions and translated audio.
    """
    await websocket.accept()
    if room_id not in rooms:
        await websocket.send_json({"error": "room_not_found"})
        await websocket.close()
        return

    if not LIVE_AUDIO_OK:
        await websocket.send_json({"error": "live_audio_module_not_available"})
        await websocket.close()
        return

    room = rooms[room_id]
    handler = get_or_create_handler(
        room_id,
        source_language=room.get("source_lang", "kn"),
        target_languages=["en", "hi", "ta", "te", "kn"],
        glossary=room.get("glossary", []),
        speaker_embedding=room.get("speaker_embedding")
    )

    await handler.handle_presenter_audio(websocket)


@app.websocket("/ws/{room_id}/listen")
async def ws_audience_listen(websocket: WebSocket, room_id: str):
    """
    WebSocket endpoint for audience members to receive captions and audio.
    """
    await websocket.accept()
    if room_id not in rooms:
        await websocket.send_json({"error": "room_not_found"})
        await websocket.close()
        return

    if LIVE_AUDIO_OK and room_id in active_handlers:
        handler = active_handlers[room_id]
        handler.audience_ws.append(websocket)
        try:
            while True:
                # Keep connection alive, receive any control messages
                data = await websocket.receive_text()
                msg = json.loads(data)
                # Handle language switch
                if msg.get("type") == "switch_language":
                    pass  # Language filtering happens on client side
        except WebSocketDisconnect:
            pass
        finally:
            if websocket in handler.audience_ws:
                handler.audience_ws.remove(websocket)
    else:
        # Fallback: just keep connection alive
        try:
            while True:
                await asyncio.sleep(5)
                await websocket.send_json({"type": "heartbeat", "status": "waiting"})
        except WebSocketDisconnect:
            pass


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline metrics
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/rooms/{room_id}/metrics")
async def get_room_metrics(room_id: str):
    """Get pipeline latency and performance metrics for a room."""
    _get_room(room_id)
    if LIVE_AUDIO_OK and room_id in active_handlers:
        return active_handlers[room_id].get_stats()
    return {"phrase_count": 0, "avg_ms": 0, "p50_ms": 0, "p95_ms": 0, "status": "no_active_pipeline"}
