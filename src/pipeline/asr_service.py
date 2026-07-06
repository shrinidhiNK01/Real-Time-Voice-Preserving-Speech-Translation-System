import torch

from src.audio.io import load_audio
from src.audio.preprocess import standardize_audio
from src.audio.features import create_mel_spectrogram
from src.asr.model import KannadaCTCASR
from src.asr.tokenizer import KannadaCharTokenizer
from src.asr.decode import ctc_greedy_decode


class ASRService:
    """Wraps the trained ASR model for pipeline use."""

    def __init__(self, checkpoint_path, tokenizer_path):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = KannadaCharTokenizer.load(tokenizer_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        model_config = checkpoint["config"]["model"]

        self.model = KannadaCTCASR(
            n_mels=model_config["n_mels"],
            vocab_size=self.tokenizer.vocab_size,
            hidden_size=model_config["hidden_size"],
            num_lstm_layers=model_config["num_lstm_layers"],
            dropout=model_config["dropout"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file to text."""
        waveform, sample_rate = load_audio(audio_path)
        waveform, sample_rate = standardize_audio(waveform, sample_rate)

        mel = create_mel_spectrogram(waveform, sample_rate)
        mel = mel.squeeze(0).transpose(0, 1).unsqueeze(0).to(self.device)

        logits = self.model(mel)
        prediction = ctc_greedy_decode(logits, self.tokenizer)[0]

        return prediction
