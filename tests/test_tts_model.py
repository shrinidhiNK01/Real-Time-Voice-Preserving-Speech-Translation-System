"""Tests for TTS model forward pass."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tts.model import SpeakerConditionedTTS


def test_tts_model_forward_with_durations():
    model = SpeakerConditionedTTS(
        vocab_size=50, n_mels=80, d_model=64, nhead=4,
        num_encoder_layers=2, num_decoder_layers=2,
        dim_feedforward=128, num_speakers=5,
        speaker_embedding_size=32, dropout=0.1,
    )

    text_ids = torch.randint(0, 50, (2, 10))
    speaker_ids = torch.tensor([0, 3])
    durations = torch.ones(2, 10, dtype=torch.long) * 5  # 5 frames per token

    mel_pred, duration_pred = model(text_ids, speaker_ids, durations)

    assert mel_pred.shape[0] == 2
    assert mel_pred.shape[2] == 80  # n_mels
    assert duration_pred.shape == (2, 10)


def test_tts_model_inference_mode():
    model = SpeakerConditionedTTS(
        vocab_size=30, n_mels=80, d_model=64, nhead=4,
        num_encoder_layers=1, num_decoder_layers=1,
        dim_feedforward=64, num_speakers=2,
        speaker_embedding_size=16, dropout=0.0,
    )
    model.eval()

    text_ids = torch.randint(0, 30, (1, 5))
    speaker_ids = torch.tensor([1])

    with torch.no_grad():
        mel_pred, duration_pred = model(text_ids, speaker_ids)

    assert mel_pred.shape[0] == 1
    assert mel_pred.shape[2] == 80
