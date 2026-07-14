"""
Project Saraswati — Live Audio Processing WebSocket Handler
Receives audio chunks from the presenter's browser via WebSocket,
processes through VAD → ASR → Translation → TTS pipeline,
and broadcasts results (captions + audio) to audience.
"""
import asyncio
import base64
import json
import time
import numpy as np
from typing import Dict, List, Optional
from fastapi import WebSocket, WebSocketDisconnect

from src.audio.vad import PhraseEndpointer, VADConfig, PhraseEvent


class LiveAudioHandler:
    """
    Manages the real-time audio processing for a single room.
    One instance per active room.
    """

    def __init__(
        self,
        room_id: str,
        source_language: str = "kn",
        target_languages: Optional[List[str]] = None,
        speaker_embedding: Optional[np.ndarray] = None,
        glossary: Optional[List[dict]] = None,
        asr_service=None,
        translation_service=None,
        tts_service=None,
    ):
        self.room_id = room_id
        self.source_language = source_language
        self.target_languages = target_languages or ["en"]
        self.speaker_embedding = speaker_embedding
        self.glossary = glossary or []

        # Services (injected, None = mock mode)
        self.asr = asr_service
        self.translation = translation_service
        self.tts = tts_service

        # VAD + Endpointing
        self.vad_config = VADConfig(
            sample_rate=16000,
            frame_size_ms=20,
            silence_threshold_ms=500,
            min_phrase_ms=300,
            max_phrase_ms=8000,
        )
        self.endpointer = PhraseEndpointer(config=self.vad_config)

        # Connected audience WebSockets
        self.audience_ws: List[WebSocket] = []
        self.presenter_ws: Optional[WebSocket] = None

        # Metrics
        self.phrase_count = 0
        self.total_latency_sum = 0.0
        self.latencies: List[float] = []
        self.is_active = True

    async def handle_presenter_audio(self, websocket: WebSocket):
        """
        Receive raw audio frames from the presenter and process them.
        Audio is sent as base64-encoded 16kHz mono PCM float32.
        """
        self.presenter_ws = websocket
        try:
            while self.is_active:
                data = await websocket.receive_text()
                msg = json.loads(data)

                if msg.get("type") == "audio_frame":
                    # Decode the audio frame
                    audio_b64 = msg["data"]
                    audio_bytes = base64.b64decode(audio_b64)
                    frame = np.frombuffer(audio_bytes, dtype=np.float32)

                    # Push through VAD/endpointer
                    phrase = self.endpointer.push_frame(frame)

                    if phrase is not None:
                        # Process the endpointed phrase
                        await self._process_phrase(phrase)

                elif msg.get("type") == "stop":
                    # Flush remaining audio
                    final = self.endpointer.flush()
                    if final:
                        await self._process_phrase(final)
                    self.is_active = False
                    break

        except WebSocketDisconnect:
            pass
        finally:
            self.presenter_ws = None

    async def _process_phrase(self, phrase: PhraseEvent):
        """Process a complete phrase through the pipeline."""
        self.phrase_count += 1
        start_time = time.time()

        result = {
            "type": "phrase_result",
            "phrase_id": phrase.phrase_id,
            "sequence": phrase.sequence,
            "source_language": self.source_language,
            "duration_ms": phrase.duration_ms,
            "timestamps": {},
        }

        # ─── ASR ─────────────────────────────────────────────────────────
        asr_start = time.time()
        if self.asr is not None:
            try:
                transcript = self.asr.transcribe_array(phrase.audio, sample_rate=16000)
            except Exception as e:
                transcript = f"[ASR error: {e}]"
        else:
            # Mock transcript
            transcript = self._mock_transcript(phrase)
        asr_end = time.time()
        result["transcript"] = transcript
        result["timestamps"]["asr_ms"] = (asr_end - asr_start) * 1000

        # Send partial/final transcript to all connections
        await self._broadcast({
            "type": "caption",
            "phrase_id": phrase.phrase_id,
            "original": transcript,
            "language": self.source_language,
            "is_final": True,
        })

        # ─── Glossary ────────────────────────────────────────────────────
        for entry in self.glossary:
            src = entry.get("source_term", "")
            tgt = entry.get("target_term", "")
            if src and src in transcript:
                transcript = transcript.replace(src, tgt)

        # ─── Translation ─────────────────────────────────────────────────
        trans_start = time.time()
        translations = {}
        for lang in self.target_languages:
            if lang == self.source_language:
                translations[lang] = transcript
            elif self.translation is not None:
                try:
                    translations[lang] = self.translation.translate(
                        transcript, target_lang=lang
                    )
                except Exception:
                    translations[lang] = f"[Translation unavailable for {lang}]"
            else:
                translations[lang] = self._mock_translate(transcript, lang)
        trans_end = time.time()
        result["translations"] = translations
        result["timestamps"]["translation_ms"] = (trans_end - trans_start) * 1000

        # Broadcast translated captions
        for lang, text in translations.items():
            await self._broadcast({
                "type": "translated_caption",
                "phrase_id": phrase.phrase_id,
                "text": text,
                "language": lang,
            })

        # ─── TTS ─────────────────────────────────────────────────────────
        tts_start = time.time()
        audio_outputs = {}
        for lang, text in translations.items():
            if self.tts is not None:
                try:
                    tts_result = self.tts.synthesize(
                        text,
                        speaker_embedding=self.speaker_embedding,
                        target_language=lang,
                    )
                    audio_outputs[lang] = tts_result["audio"]
                except Exception:
                    pass
            else:
                # Mock: short silence
                audio_outputs[lang] = np.zeros(4000, dtype=np.float32)
        tts_end = time.time()
        result["timestamps"]["tts_ms"] = (tts_end - tts_start) * 1000

        # Send audio to audience (base64 encoded for WebSocket transport)
        for lang, audio in audio_outputs.items():
            audio_b64 = base64.b64encode(audio.tobytes()).decode("ascii")
            await self._broadcast({
                "type": "translated_audio",
                "phrase_id": phrase.phrase_id,
                "language": lang,
                "audio_b64": audio_b64,
                "sample_rate": 16000,
            }, target_lang=lang)

        # ─── Metrics ─────────────────────────────────────────────────────
        total_ms = (time.time() - start_time) * 1000
        self.total_latency_sum += total_ms
        self.latencies.append(total_ms)

        result["timestamps"]["total_ms"] = total_ms
        result["latency"] = {
            "vad_ms": phrase.duration_ms,
            "asr_ms": result["timestamps"]["asr_ms"],
            "translation_ms": result["timestamps"]["translation_ms"],
            "tts_ms": result["timestamps"]["tts_ms"],
            "total_ms": total_ms,
        }

        # Send metrics
        await self._broadcast({
            "type": "latency",
            "phrase_id": phrase.phrase_id,
            "vad": result["timestamps"].get("asr_ms", 0),
            "asr": result["timestamps"]["asr_ms"],
            "nmt": result["timestamps"]["translation_ms"],
            "tts": result["timestamps"]["tts_ms"],
            "total": total_ms,
        })

    async def _broadcast(self, message: dict, target_lang: str = None):
        """Send message to all connected audience WebSockets."""
        dead = []
        targets = self.audience_ws.copy()
        if self.presenter_ws:
            targets.append(self.presenter_ws)

        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)

        for ws in dead:
            if ws in self.audience_ws:
                self.audience_ws.remove(ws)

    def _mock_transcript(self, phrase: PhraseEvent) -> str:
        """Generate mock transcript for demo."""
        mock_phrases = [
            "ನಮಸ್ಕಾರ, ಈ ಯೋಜನೆಯ ಬಗ್ಗೆ ಮಾತನಾಡೋಣ",
            "ಇದು ಬಹುಭಾಷಾ ಭಾಷಣ ಅನುವಾದ ವ್ಯವಸ್ಥೆ",
            "ನೈಜ ಸಮಯದ ಧ್ವನಿ ಗುರುತಿಸುವಿಕೆ",
            "ಕನ್ನಡದಿಂದ ಇಂಗ್ಲಿಷ್‌ಗೆ ಅನುವಾದ",
        ]
        idx = (phrase.sequence - 1) % len(mock_phrases)
        return f"{mock_phrases[idx]} [MOCK]"

    def _mock_translate(self, text: str, target_lang: str) -> str:
        """Generate mock translation."""
        mock_translations = {
            "en": "Hello, let's talk about this project",
            "hi": "नमस्ते, इस परियोजना के बारे में बात करते हैं",
            "ta": "வணக்கம், இந்த திட்டத்தைப் பற்றி பேசுவோம்",
            "te": "నమస్కారం, ఈ ప్రాజెక్ట్ గురించి మాట్లాడుదాం",
        }
        return f"{mock_translations.get(target_lang, text)} [MOCK]"

    def get_stats(self) -> dict:
        """Get pipeline statistics."""
        if not self.latencies:
            return {"phrase_count": 0, "avg_ms": 0, "p50_ms": 0, "p95_ms": 0}
        sorted_lat = sorted(self.latencies)
        n = len(sorted_lat)
        return {
            "phrase_count": self.phrase_count,
            "avg_ms": self.total_latency_sum / n,
            "p50_ms": sorted_lat[int(n * 0.5)],
            "p95_ms": sorted_lat[min(int(n * 0.95), n - 1)],
            "max_ms": sorted_lat[-1],
        }


# Registry of active room handlers
active_handlers: Dict[str, LiveAudioHandler] = {}


def get_or_create_handler(room_id: str, **kwargs) -> LiveAudioHandler:
    """Get or create a LiveAudioHandler for a room."""
    if room_id not in active_handlers:
        active_handlers[room_id] = LiveAudioHandler(room_id=room_id, **kwargs)
    return active_handlers[room_id]


def remove_handler(room_id: str):
    """Remove a room handler when session ends."""
    if room_id in active_handlers:
        active_handlers[room_id].is_active = False
        del active_handlers[room_id]
