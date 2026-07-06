from pathlib import Path
import random

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.audio.io import load_audio
from src.audio.features import create_mel_spectrogram


class SpeakerDataset(Dataset):
    """
    Dataset for speaker encoder training.
    Returns random fixed-length mel clips with speaker labels.
    """

    def __init__(
        self,
        csv_path: str,
        clip_seconds: float = 2.0,
        sample_rate: int = 16_000,
        n_mels: int = 80,
    ):
        self.df = pd.read_csv(csv_path)
        self.clip_samples = int(clip_seconds * sample_rate)
        self.sample_rate = sample_rate
        self.n_mels = n_mels

        speakers = sorted(self.df["speaker_id"].astype(str).unique())

        self.speaker_to_label = {
            speaker_id: index
            for index, speaker_id in enumerate(speakers)
        }

    def __len__(self):
        return len(self.df)

    def _random_clip(self, waveform):
        """Extract a random fixed-length clip from a waveform."""
        total_samples = waveform.shape[1]

        if total_samples >= self.clip_samples:
            max_start = total_samples - self.clip_samples
            start = random.randint(0, max_start)
            return waveform[:, start:start + self.clip_samples]

        padding = self.clip_samples - total_samples

        return torch.nn.functional.pad(
            waveform,
            (0, padding),
        )

    def __getitem__(self, index):
        row = self.df.iloc[index]

        waveform, sample_rate = load_audio(
            Path(row["processed_audio_path"])
        )

        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate}, got {sample_rate}"
            )

        waveform = self._random_clip(waveform)

        mel = create_mel_spectrogram(
            waveform,
            sample_rate=sample_rate,
            n_mels=self.n_mels,
        )

        # [1, n_mels, time] -> [time, n_mels]
        mel = mel.squeeze(0).transpose(0, 1)

        speaker_id = str(row["speaker_id"])
        speaker_label = self.speaker_to_label[speaker_id]

        return {
            "mel": mel,
            "speaker_label": torch.tensor(
                speaker_label,
                dtype=torch.long,
            ),
            "speaker_id": speaker_id,
            "audio_path": str(row["processed_audio_path"]),
        }
