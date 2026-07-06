"""Tests for speaker encoder model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.speaker.model import SpeakerEncoder


def test_speaker_encoder_forward():
    model = SpeakerEncoder(
        n_mels=80, hidden_size=64, embedding_size=128,
        num_speakers=10, num_layers=2, dropout=0.1,
    )

    mels = torch.randn(4, 50, 80)  # batch=4, time=50, mels=80
    lengths = torch.tensor([50, 40, 30, 50])

    embedding, logits = model(mels, lengths)

    assert embedding.shape == (4, 128)
    assert logits.shape == (4, 10)


def test_speaker_embedding_normalized():
    model = SpeakerEncoder(
        n_mels=80, hidden_size=32, embedding_size=64,
        num_speakers=5, num_layers=1, dropout=0.0,
    )

    mels = torch.randn(2, 30, 80)
    embedding, _ = model(mels)

    # Embeddings should be L2-normalized
    norms = torch.norm(embedding, p=2, dim=1)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)
