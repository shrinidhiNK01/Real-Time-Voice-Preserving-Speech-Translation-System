"""
Project Saraswati — Voice Activity Detection (VAD) Module
Energy-based + WebRTC VAD for real-time phrase endpointing.
"""
import torch
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass, field
import time


@dataclass
class PhraseEvent:
    """Represents a detected speech phrase."""
    phrase_id: str
    audio: np.ndarray           # mono 16kHz PCM float32
    start_time: float           # seconds since session start
    end_time: float
    duration_ms: float
    sequence: int
    is_final: bool = True


@dataclass
class VADConfig:
    """Configuration for VAD and endpointing."""
    sample_rate: int = 16000
    frame_size_ms: int = 20     # 20ms frames
    silence_threshold_ms: int = 500   # silence to trigger endpoint
    min_phrase_ms: int = 300
    max_phrase_ms: int = 8000
    energy_threshold: float = 0.01    # RMS energy threshold
    pre_speech_pad_ms: int = 100      # padding before speech
    post_speech_pad_ms: int = 50      # padding after speech


class EnergyVAD:
    """
    Simple energy-based Voice Activity Detection.
    Uses RMS energy with adaptive threshold.
    """

    def __init__(self, config: VADConfig = None):
        self.config = config or VADConfig()
        self.frame_samples = int(self.config.sample_rate * self.config.frame_size_ms / 1000)
        self.energy_history: List[float] = []
        self.adaptive_threshold = self.config.energy_threshold

    def is_speech(self, frame: np.ndarray) -> bool:
        """Detect speech in a single frame using RMS energy."""
        if len(frame) == 0:
            return False
        rms = np.sqrt(np.mean(frame.astype(np.float64) ** 2))
        self.energy_history.append(rms)
        # Keep last 500 frames (~10s) for adaptive threshold
        if len(self.energy_history) > 500:
            self.energy_history = self.energy_history[-500:]
        # Adaptive: speech if above 2x the noise floor
        noise_floor = np.percentile(self.energy_history, 20) if len(self.energy_history) > 50 else 0.0
        adaptive = max(self.config.energy_threshold, noise_floor * 2.5)
        self.adaptive_threshold = adaptive
        return rms > adaptive

    def get_rms(self, frame: np.ndarray) -> float:
        """Get RMS energy of a frame."""
        if len(frame) == 0:
            return 0.0
        return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


class SileroVAD:
    """
    Silero VAD wrapper — uses the pretrained Silero model for more robust detection.
    Falls back to EnergyVAD if Silero is not available.
    """

    def __init__(self, config: VADConfig = None):
        self.config = config or VADConfig()
        self.model = None
        self.fallback = EnergyVAD(self.config)
        self._load_model()

    def _load_model(self):
        try:
            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True,
            )
            self.model = model
            self.get_speech_timestamps = utils[0]
            print("[VAD] Silero VAD loaded successfully")
        except Exception as e:
            print(f"[VAD] Silero not available, using energy-based fallback: {e}")
            self.model = None

    def is_speech(self, frame: np.ndarray) -> bool:
        if self.model is None:
            return self.fallback.is_speech(frame)
        try:
            tensor = torch.from_numpy(frame).float()
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            confidence = self.model(tensor, self.config.sample_rate).item()
            return confidence > 0.5
        except Exception:
            return self.fallback.is_speech(frame)


class PhraseEndpointer:
    """
    Buffers incoming audio frames and detects phrase boundaries.
    Emits PhraseEvent when a phrase ends (silence after speech).
    """

    def __init__(self, config: VADConfig = None, use_silero: bool = False):
        self.config = config or VADConfig()
        self.vad = SileroVAD(self.config) if use_silero else EnergyVAD(self.config)
        self.frame_samples = int(self.config.sample_rate * self.config.frame_size_ms / 1000)

        # State
        self.in_speech = False
        self.buffer: List[np.ndarray] = []
        self.silence_frames = 0
        self.phrase_seq = 0
        self.phrase_start_time = 0.0
        self.session_start = time.time()

        # Computed thresholds
        self.silence_frames_threshold = int(
            self.config.silence_threshold_ms / self.config.frame_size_ms
        )
        self.min_frames = int(self.config.min_phrase_ms / self.config.frame_size_ms)
        self.max_frames = int(self.config.max_phrase_ms / self.config.frame_size_ms)

        # Pre-speech ring buffer
        pre_frames = int(self.config.pre_speech_pad_ms / self.config.frame_size_ms)
        self.pre_buffer: List[np.ndarray] = []
        self.pre_buffer_max = max(pre_frames, 1)

    def push_frame(self, frame: np.ndarray) -> Optional[PhraseEvent]:
        """
        Push a single audio frame. Returns PhraseEvent if a phrase was endpointed.
        frame: numpy float32 array of length frame_samples
        """
        speech = self.vad.is_speech(frame)
        current_time = time.time() - self.session_start

        # Speech onset
        if not self.in_speech and speech:
            self.in_speech = True
            self.silence_frames = 0
            self.buffer = list(self.pre_buffer)  # include pre-speech padding
            self.phrase_start_time = current_time

        if self.in_speech:
            self.buffer.append(frame.copy())

            if not speech:
                self.silence_frames += 1
            else:
                self.silence_frames = 0

            buffer_frames = len(self.buffer)

            # Check endpoint conditions
            silence_endpoint = (
                self.silence_frames >= self.silence_frames_threshold
                and buffer_frames >= self.min_frames
            )
            max_duration_endpoint = buffer_frames >= self.max_frames

            if silence_endpoint or max_duration_endpoint:
                return self._emit_phrase(current_time)
        else:
            # Maintain pre-speech ring buffer
            self.pre_buffer.append(frame.copy())
            if len(self.pre_buffer) > self.pre_buffer_max:
                self.pre_buffer.pop(0)

        return None

    def _emit_phrase(self, end_time: float) -> PhraseEvent:
        """Package buffered audio as a PhraseEvent."""
        self.phrase_seq += 1
        audio = np.concatenate(self.buffer, axis=0)
        duration_ms = len(audio) / self.config.sample_rate * 1000

        event = PhraseEvent(
            phrase_id=f"phrase_{self.phrase_seq:04d}",
            audio=audio,
            start_time=self.phrase_start_time,
            end_time=end_time,
            duration_ms=duration_ms,
            sequence=self.phrase_seq,
            is_final=True,
        )

        # Reset state
        self.in_speech = False
        self.silence_frames = 0
        self.buffer = []
        self.pre_buffer = []

        return event

    def flush(self) -> Optional[PhraseEvent]:
        """Force-emit any buffered speech (e.g., at session end)."""
        if self.in_speech and len(self.buffer) >= self.min_frames:
            return self._emit_phrase(time.time() - self.session_start)
        self.in_speech = False
        self.buffer = []
        return None

    def reset(self):
        """Reset all state for a new session."""
        self.in_speech = False
        self.buffer = []
        self.silence_frames = 0
        self.phrase_seq = 0
        self.pre_buffer = []
        self.session_start = time.time()
