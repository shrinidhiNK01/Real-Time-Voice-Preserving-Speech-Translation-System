"""Inspect an audio file: sample rate, channels, duration, amplitude."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio


audio_path = "data/samples/input.wav"

waveform, sample_rate = load_audio(audio_path)

duration_seconds = waveform.shape[1] / sample_rate

print("Audio path:", audio_path)
print("Sample rate:", sample_rate)
print("Channels:", waveform.shape[0])
print("Samples:", waveform.shape[1])
print("Duration:", round(duration_seconds, 2), "seconds")
print("Min amplitude:", waveform.min().item())
print("Max amplitude:", waveform.max().item())
