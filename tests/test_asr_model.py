"""Tests for ASR model forward pass."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr.model import KannadaCTCASR


def test_model_forward_shape():
    model = KannadaCTCASR(
        n_mels=80, vocab_size=50, hidden_size=64, num_lstm_layers=2, dropout=0.1,
    )
    batch_size = 2
    time_steps = 100
    mels = torch.randn(batch_size, time_steps, 80)

    logits = model(mels)

    assert logits.shape == (batch_size, time_steps, 50)


def test_model_output_varies():
    model = KannadaCTCASR(
        n_mels=80, vocab_size=30, hidden_size=32, num_lstm_layers=1, dropout=0.0,
    )
    mels = torch.randn(1, 50, 80)

    logits = model(mels)

    # Output should not be all zeros
    assert logits.abs().sum() > 0
