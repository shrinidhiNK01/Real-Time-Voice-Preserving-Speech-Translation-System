from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.audio.io import load_audio
from src.audio.features import create_mel_spectrogram
from src.asr.augment import augment_waveform
from src.asr.specaugment import apply_spec_augment


class KannadaASRDataset(Dataset):
    """
    PyTorch Dataset for Kannada ASR training.
    Returns mel spectrograms, token IDs, and transcripts.
    """

    def __init__(
        self,
        csv_path: str,
        tokenizer,
        sample_rate: int = 16_000,
        n_mels: int = 80,
        training: bool = False,
    ):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.training = training

        required_columns = [
            "processed_audio_path",
            "transcript",
            "speaker_id",
        ]

        missing = [
            column
            for column in required_columns
            if column not in self.df.columns
        ]

        if missing:
            raise ValueError(f"Missing columns: {missing}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]

        audio_path = Path(row["processed_audio_path"])
        waveform, sample_rate = load_audio(audio_path)

        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz, got {sample_rate} Hz "
                f"for {audio_path}"
            )

        if self.training:
            waveform = augment_waveform(waveform)

        mel = create_mel_spectrogram(
            waveform=waveform,
            sample_rate=sample_rate,
            n_mels=self.n_mels,
        )

        # [1, n_mels, time] -> [time, n_mels]
        mel = mel.squeeze(0).transpose(0, 1)

        if self.training:
            mel = apply_spec_augment(mel)

        transcript = str(row["transcript"])
        token_ids = self.tokenizer.encode(transcript)

        return {
            "mel": mel,
            "tokens": torch.tensor(token_ids, dtype=torch.long),
            "transcript": transcript,
            "speaker_id": str(row["speaker_id"]),
            "audio_path": str(audio_path),
        }
