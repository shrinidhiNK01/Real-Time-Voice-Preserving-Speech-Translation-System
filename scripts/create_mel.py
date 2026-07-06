"""Create and save a mel spectrogram from a processed audio file."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio
from src.audio.features import create_mel_spectrogram


audio_path = "data/processed/sample_standard.wav"
output_path = "outputs/mel_spectrogram.png"

waveform, sample_rate = load_audio(audio_path)

mel = create_mel_spectrogram(waveform, sample_rate)

Path("outputs").mkdir(exist_ok=True)

plt.figure(figsize=(12, 5))
plt.imshow(mel.squeeze(0).numpy(), aspect="auto", origin="lower")
plt.title("Log Mel Spectrogram")
plt.xlabel("Time frames")
plt.ylabel("Mel frequency bins")
plt.colorbar()
plt.tight_layout()
plt.savefig(output_path, dpi=150)

torch.save(mel, "outputs/sample_mel.pt")

print("Mel shape:", tuple(mel.shape))
print("Saved image:", output_path)
print("Saved tensor: outputs/sample_mel.pt")
