from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.audio.io import load_audio
from src.audio.features import create_mel_spectrogram


class TTSDataset(Dataset):
    """
    Dataset for TTS training.
    Returns text token IDs, mel spectrograms, and speaker IDs.
    """

    def __init__(
        self,
        csv_path,
        tokenizer,
        sample_rate=22050,
        n_mels=80,
    ):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.n_mels = n_mels

        speakers = sorted(
            self.df["speaker_id"].astype(str).unique()
        )

        self.speaker_to_id = {
            speaker: index
            for index, speaker in enumerate(speakers)
        }

    @property
    def num_speakers(self):
        return len(self.speaker_to_id)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        waveform, sample_rate = load_audio(
            Path(row["processed_audio_path"])
        )

        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz, got {sample_rate}. "
                "Your preprocessing must resample all TTS audio first."
            )

        mel = create_mel_spectrogram(
            waveform=waveform,
            sample_rate=sample_rate,
            n_mels=self.n_mels,
        )

        # [1, n_mels, time] -> [time, n_mels]
        mel = mel.squeeze(0).transpose(0, 1)

        speaker_id = str(row["speaker_id"])

        return {
            "text_ids": torch.tensor(
                self.tokenizer.encode(row["transcript"]),
                dtype=torch.long,
            ),
            "mel": mel,
            "speaker_id": torch.tensor(
                self.speaker_to_id[speaker_id],
                dtype=torch.long,
            ),
            "text": str(row["transcript"]),
        }
