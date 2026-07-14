from pathlib import Path
import torch

from src.audio.io import load_audio
from src.audio.preprocess import standardize_audio
from src.audio.features import create_mel_spectrogram
from src.speaker.model import SpeakerEncoder


class SpeakerService:
    """Wraps the trained speaker encoder for pipeline use."""

    def __init__(self, checkpoint_path):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.config = checkpoint["config"]

        self.model = SpeakerEncoder(
            n_mels=self.config["data"]["n_mels"],
            hidden_size=self.config["model"]["hidden_size"],
            embedding_size=self.config["model"]["embedding_size"],
            num_speakers=len(checkpoint["speaker_to_label"]),
            num_layers=self.config["model"]["num_layers"],
            dropout=self.config["model"]["dropout"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def extract_embedding(self, audio_path: str) -> torch.Tensor:
        """Extract speaker embedding from an audio file."""
        waveform, sample_rate = load_audio(Path(audio_path))
        waveform, sample_rate = standardize_audio(waveform, sample_rate)

        mel = create_mel_spectrogram(
            waveform,
            sample_rate=sample_rate,
            n_mels=self.config["data"]["n_mels"],
        )

        mel = mel.squeeze(0).transpose(0, 1).unsqueeze(0)
        mel = mel.to(self.device)

        lengths = torch.tensor([mel.shape[1]], device=self.device)

        embedding, _ = self.model(mel, lengths)

        return embedding.cpu()

    @torch.no_grad()
    def extract_embedding_from_array(self, waveform_array, sample_rate: int = 16000) -> torch.Tensor:
        """Extract speaker embedding from a raw audio array (1D float32 PCM)."""
        waveform = torch.from_numpy(waveform_array).float().unsqueeze(0)
        waveform, sample_rate = standardize_audio(waveform, sample_rate)

        mel = create_mel_spectrogram(
            waveform,
            sample_rate=sample_rate,
            n_mels=self.config["data"]["n_mels"],
        )

        mel = mel.squeeze(0).transpose(0, 1).unsqueeze(0)
        mel = mel.to(self.device)

        lengths = torch.tensor([mel.shape[1]], device=self.device)

        embedding, _ = self.model(mel, lengths)

        return embedding.cpu()
