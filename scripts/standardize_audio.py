"""Standardize audio to 16kHz mono with peak normalization."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio, save_audio
from src.audio.preprocess import standardize_audio


input_path = "data/samples/input.wav"
output_path = "data/processed/sample_standard.wav"

waveform, sample_rate = load_audio(input_path)

standard_waveform, standard_sample_rate = standardize_audio(
    waveform, sample_rate,
)

save_audio(standard_waveform, standard_sample_rate, output_path)

print("Saved standardized audio:", output_path)
print("Sample rate:", standard_sample_rate)
print("Channels:", standard_waveform.shape[0])
