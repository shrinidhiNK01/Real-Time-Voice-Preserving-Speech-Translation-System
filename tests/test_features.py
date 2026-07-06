"""Tests for mel spectrogram feature extraction."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.features import create_mel_spectrogram


def test_mel_spectrogram_shape():
    waveform = torch.randn(1, 16000)  # 1 second of audio at 16kHz
    mel = create_mel_spectrogram(waveform, sample_rate=16000)

    assert mel.shape[0] == 1   # channels
    assert mel.shape[1] == 80  # n_mels
    assert mel.shape[2] > 0   # time frames


def test_mel_spectrogram_different_n_mels():
    waveform = torch.randn(1, 16000)
    mel = create_mel_spectrogram(waveform, sample_rate=16000, n_mels=40)

    assert mel.shape[1] == 40
