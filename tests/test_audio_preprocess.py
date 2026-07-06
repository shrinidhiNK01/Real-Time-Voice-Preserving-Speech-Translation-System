"""Tests for audio preprocessing module."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.preprocess import convert_to_mono, peak_normalize, resample_audio


def test_convert_stereo_to_mono():
    stereo = torch.tensor([[1.0, 3.0], [3.0, 5.0]])
    mono = convert_to_mono(stereo)
    assert mono.shape == (1, 2)
    assert torch.allclose(mono, torch.tensor([[2.0, 4.0]]))


def test_convert_mono_stays_mono():
    mono = torch.tensor([[1.0, 2.0, 3.0]])
    result = convert_to_mono(mono)
    assert result.shape == (1, 3)
    assert torch.allclose(result, mono)


def test_peak_normalize():
    waveform = torch.tensor([[0.0, 0.5, -1.0]])
    normalized = peak_normalize(waveform)
    assert normalized.abs().max() <= 0.95


def test_peak_normalize_silent():
    waveform = torch.zeros(1, 100)
    normalized = peak_normalize(waveform)
    assert normalized.abs().max() == 0.0


def test_resample_same_rate():
    waveform = torch.randn(1, 16000)
    result = resample_audio(waveform, 16000, 16000)
    assert torch.allclose(result, waveform)
