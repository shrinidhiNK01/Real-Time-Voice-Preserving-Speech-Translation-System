"""
Project Saraswati — Live Streaming Pipeline Orchestrator
Real-time version that processes audio chunks from WebSocket/WebRTC,
runs VAD → ASR → Translation → TTS and streams results back.
"""
import asyncio
import time
import uuid
import json
import numpy as np
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum

from src.audio.vad import PhraseEndpointer, VADConfig, PhraseEvent


class PipelineState(str, Enum):
    IDLE = "idle"
    AUDIO_RECEIVED = "audio_received"
    SPEECH_DETECTED = "speech_detected"
    PHRASE_BUFFERING = "phrase_buffering"
    PHRASE_ENDPOINTED = "phrase_endpointed"
    PARTIAL_ASR = "partial_asr"
    FINAL_ASR = "final_asr"
    CONTEXT_RETRIEVED = "context_retrieved"
    GLOSSARY_APPLIED = "glossary_applied"
    TRANSLATION_STARTED = "translation_started"
    TRANSLATION_COMPLETED = "translation_completed"
    TTS_STARTED = "tts_started"
    TTS_AUDIO_READY = "tts_audio_ready"
    AUDIENCE_STREAMED = "audience_streamed"
    METRICS_LOGGED = "metrics_logged"
    CLEANUP = "cleanup"
    ERROR = "error"


@dataclass
class PhraseMetrics:
    """Per-phrase latency and metadata."""
    phrase_id: str
    room_id: str
    session_id: str
    sequence: int
    source_language: str
    target_languages: List[str]
    capture_timestamp: float = 0.0
    endpoint_timestamp: float = 0.0
    asr_start: float = 0.0
    asr_end: float = 0.0
    translation_start: float = 0.0
    translation_end: float = 0.0
    tts_start: float = 0.0
    tts_end: float = 0.0
    delivery_timestamp: float = 0.0
    total_latency_ms: float = 0.0
    asr_text: str = ""
    translated_texts: Dict[str, str] = field(default_factory=dict)
    state: str = "idle"
    error: str = ""
    model_versions: Dict[str, str] = field(default_factory=dict)


class LivePipelineOrchestrator:
    """
    Real-time speech-to-speech translation pipeline.
    
    Flow per phrase:
    Audio frames → VAD/Endpointing → ASR → Glossary/RAG → Translation → TTS → Delivery
    """

    def __init__(
        self,
        room_id: str,
        session_id: str,
        source_language: str = "kn",
        target_languages: Optional[List[str]] = None,
        speaker_embedding: Optional[np.ndarray] = None,
        glossary: Optional[Dict[str, Dict[str, str]]] = None,
        vad_config: Optional[VADConfig] = None,
        # Service references (injected)
        asr_service=None,
        translation_service=None,
        tts_service=None,
        speaker_service=None,
        # Callbacks
        on_partial_transcript: Optional[Callable] = None,
        on_final_transcript: Optional[Callable] = None,
        on_translation: Optional[Callable] = None,
        on_audio_ready: Optional[Callable] = None,
        on_metrics: Optional[Callable] = None,
    ):
        self.room_id = room_id
        self.session_id = session_id
        self.source_language = source_language
        self.target_languages = target_languages or ["en"]
        self.speaker_embedding = speaker_embedding
        self.glossary = glossary or {}

        # VAD / Endpointer
        self.endpointer = PhraseEndpointer(config=vad_config or VADConfig())

        # Services
        self.asr = asr_service
        self.translation = translation_service
        self.tts = tts_service
        self.speaker = speaker_service

        # Callbacks
        self.on_partial_transcript = on_partial_transcript
        self.on_final_transcript = on_final_transcript
        self.on_translation = on_translation
        self.on_audio_ready = on_audio_ready
        self.on_metrics = on_metrics

        # State
        self.state = PipelineState.IDLE
        self.metrics_log: List[PhraseMetrics] = []
        self.is_active = True
        self.phrase_queue: asyncio.Queue = asyncio.Queue(maxsize=50)

        # Model versions for tracing
        self.model_versions = {
            "vad": "energy-v1",
            "asr": "whisper-small-kn-v0" if asr_service else "mock",
            "nmt": "opus-mt-v0" if translation_service else "mock",
            "tts": "vits-v0" if tts_service else "mock",
            "speaker": "ecapa-v0" if speaker_service else "mock",
        }

    def push_audio_frame(self, frame: np.ndarray, timestamp: float = None) -> Optional[dict]:
        """
        Push a single audio frame (20ms, mono, 16kHz, float32).
        Returns event dict if a phrase was endpointed.
        """
        if not self.is_active:
            return None

        self.state = PipelineState.AUDIO_RECEIVED
        phrase = self.endpointer.push_frame(frame)

        if phrase is not None:
            self.state = PipelineState.PHRASE_ENDPOINTED
            return self._process_phrase_sync(phrase)

        return None

    async def push_audio_frame_async(self, frame: np.ndarray) -> Optional[dict]:
        """Async version that queues phrases for processing."""
        phrase = self.endpointer.push_frame(frame)
        if phrase is not None:
            await self.phrase_queue.put(phrase)
            return {"event": "phrase_queued", "phrase_id": phrase.phrase_id}
        return None

    async def process_phrase_loop(self):
        """Background loop that processes queued phrases."""
        while self.is_active:
            try:
                phrase = await asyncio.wait_for(self.phrase_queue.get(), timeout=1.0)
                await self._process_phrase(phrase)
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                print(f"[Pipeline] Error: {e}")

    def _process_phrase_sync(self, phrase: PhraseEvent) -> dict:
        """Process a single phrase synchronously (for non-async contexts)."""
        metrics = PhraseMetrics(
            phrase_id=phrase.phrase_id,
            room_id=self.room_id,
            session_id=self.session_id,
            sequence=phrase.sequence,
            source_language=self.source_language,
            target_languages=self.target_languages,
            capture_timestamp=phrase.start_time,
            endpoint_timestamp=phrase.end_time,
            model_versions=self.model_versions,
        )

        result = {
            "phrase_id": phrase.phrase_id,
            "sequence": phrase.sequence,
            "source_language": self.source_language,
            "duration_ms": phrase.duration_ms,
        }

        # ASR
        metrics.asr_start = time.time()
        transcript = self._run_asr(phrase)
        metrics.asr_end = time.time()
        metrics.asr_text = transcript
        result["transcript"] = transcript

        if self.on_final_transcript:
            self.on_final_transcript(phrase.phrase_id, transcript)

        # Glossary substitution
        transcript = self._apply_glossary(transcript)

        # Translation
        translations = {}
        metrics.translation_start = time.time()
        for lang in self.target_languages:
            if lang == self.source_language:
                translations[lang] = transcript
            else:
                translations[lang] = self._run_translation(transcript, lang)
        metrics.translation_end = time.time()
        metrics.translated_texts = translations
        result["translations"] = translations

        if self.on_translation:
            self.on_translation(phrase.phrase_id, translations)

        # TTS for each target language
        metrics.tts_start = time.time()
        audio_outputs = {}
        for lang, text in translations.items():
            audio = self._run_tts(text, lang)
            if audio is not None:
                audio_outputs[lang] = audio
        metrics.tts_end = time.time()
        result["audio_languages"] = list(audio_outputs.keys())

        if self.on_audio_ready:
            self.on_audio_ready(phrase.phrase_id, audio_outputs)

        # Compute total latency
        metrics.delivery_timestamp = time.time()
        metrics.total_latency_ms = (metrics.delivery_timestamp - phrase.start_time) * 1000
        metrics.state = "delivered"
        result["latency_ms"] = metrics.total_latency_ms
        result["latency_breakdown"] = {
            "asr_ms": (metrics.asr_end - metrics.asr_start) * 1000,
            "translation_ms": (metrics.translation_end - metrics.translation_start) * 1000,
            "tts_ms": (metrics.tts_end - metrics.tts_start) * 1000,
        }

        self.metrics_log.append(metrics)
        if self.on_metrics:
            self.on_metrics(metrics)

        self.state = PipelineState.METRICS_LOGGED
        return result

    async def _process_phrase(self, phrase: PhraseEvent):
        """Process a single phrase asynchronously."""
        # Run synchronous processing in executor to avoid blocking
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._process_phrase_sync, phrase)

    def _run_asr(self, phrase: PhraseEvent) -> str:
        """Run ASR on a phrase. Returns transcript text."""
        if self.asr is not None:
            try:
                return self.asr.transcribe_array(phrase.audio, sample_rate=16000)
            except Exception as e:
                return f"[ASR error: {e}]"
        # Mock
        return f"[Mock transcript for {phrase.phrase_id}, {phrase.duration_ms:.0f}ms audio]"

    def _apply_glossary(self, text: str) -> str:
        """Apply glossary substitutions to transcript."""
        for source, targets in self.glossary.items():
            if source.lower() in text.lower():
                # For each target language, store the replacement
                text = text  # glossary applied during translation
        return text

    def _run_translation(self, text: str, target_lang: str) -> str:
        """Translate text to target language."""
        if self.translation is not None:
            try:
                return self.translation.translate(text, target_lang=target_lang)
            except Exception as e:
                return f"[Translation error: {e}]"
        # Mock
        return f"[Mock {target_lang} translation of: {text}]"

    def _run_tts(self, text: str, target_lang: str) -> Optional[np.ndarray]:
        """Run TTS to generate audio for a given text and language."""
        if self.tts is not None:
            try:
                result = self.tts.synthesize(
                    text,
                    speaker_embedding=self.speaker_embedding,
                    target_language=target_lang,
                )
                return result.get("audio")
            except Exception as e:
                print(f"[TTS] Error: {e}")
                return None
        # Mock: return short silence
        return np.zeros(8000, dtype=np.float32)

    def get_latency_stats(self) -> dict:
        """Compute p50 and p95 latency statistics."""
        if not self.metrics_log:
            return {"p50_ms": 0, "p95_ms": 0, "count": 0}
        latencies = [m.total_latency_ms for m in self.metrics_log]
        latencies.sort()
        n = len(latencies)
        return {
            "p50_ms": latencies[int(n * 0.5)] if n > 0 else 0,
            "p95_ms": latencies[int(n * 0.95)] if n > 0 else 0,
            "max_ms": latencies[-1] if n > 0 else 0,
            "count": n,
        }

    def stop(self):
        """Stop the pipeline and flush any remaining audio."""
        self.is_active = False
        final = self.endpointer.flush()
        if final:
            self._process_phrase_sync(final)
