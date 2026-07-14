"""
Project Saraswati — TTS Pipeline Service
Wraps the SpeakerConditionedTTS model for inference in the live pipeline.
"""
import torch
import numpy as np
from pathlib import Path
from typing import Optional
import time


class TTSService:
    """
    Text-to-speech service that generates mel spectrograms
    conditioned on a cached speaker embedding, then runs a vocoder.
    """

    def __init__(
        self,
        tts_checkpoint: Optional[str] = None,
        vocoder_checkpoint: Optional[str] = None,
        device: str = "cpu",
    ):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.tts_model = None
        self.vocoder = None
        self.tokenizer = None
        self.loaded = False

        if tts_checkpoint and Path(tts_checkpoint).exists():
            self._load_tts(tts_checkpoint)
        if vocoder_checkpoint and Path(vocoder_checkpoint).exists():
            self._load_vocoder(vocoder_checkpoint)

    def _load_tts(self, path: str):
        """Load TTS acoustic model."""
        try:
            from src.tts.model import SpeakerConditionedTTS
            from src.tts.tokenizer import TTSTokenizer

            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            config = ckpt.get("config", {})

            self.tokenizer = TTSTokenizer(
                vocab_file=config.get("vocab_file", ""),
                language=config.get("language", "kn"),
            )

            self.tts_model = SpeakerConditionedTTS(
                vocab_size=config.get("vocab_size", 256),
                n_mels=config.get("n_mels", 80),
                d_model=config.get("d_model", 256),
                nhead=config.get("nhead", 4),
                num_encoder_layers=config.get("num_encoder_layers", 4),
                num_decoder_layers=config.get("num_decoder_layers", 4),
                speaker_embedding_size=config.get("speaker_embedding_dim", 64),
            )

            if "model_state_dict" in ckpt:
                self.tts_model.load_state_dict(ckpt["model_state_dict"])

            self.tts_model.to(self.device).eval()
            self.loaded = True
            print(f"[TTS] Model loaded from {path}")
        except Exception as e:
            print(f"[TTS] Failed to load model: {e}")

    def _load_vocoder(self, path: str):
        """Load vocoder (Griffin-Lim or neural vocoder)."""
        try:
            from src.vocoder.model import SimpleVocoder
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
            self.vocoder = SimpleVocoder()
            if "model_state_dict" in ckpt:
                self.vocoder.load_state_dict(ckpt["model_state_dict"])
            self.vocoder.to(self.device).eval()
            print(f"[TTS] Vocoder loaded from {path}")
        except Exception as e:
            print(f"[TTS] Vocoder not loaded: {e}, using Griffin-Lim fallback")

    def synthesize(
        self,
        text: str,
        speaker_embedding: Optional[torch.Tensor] = None,
        target_language: str = "en",
        sample_rate: int = 22050,
    ) -> dict:
        """
        Synthesize speech from text.
        Returns dict with 'audio' (numpy float32), 'sample_rate', 'duration_ms', 'latency_ms'.
        """
        start = time.time()

        if not self.loaded or self.tts_model is None:
            # Return silence as fallback
            duration_s = max(0.5, len(text.split()) * 0.3)
            silence = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
            return {
                "audio": silence,
                "sample_rate": sample_rate,
                "duration_ms": duration_s * 1000,
                "latency_ms": (time.time() - start) * 1000,
                "is_mock": True,
            }

        with torch.no_grad():
            # Tokenize text
            token_ids = self.tokenizer.encode(text)
            text_tensor = torch.LongTensor([token_ids]).to(self.device)

            # Generate mel spectrogram
            if speaker_embedding is not None:
                if isinstance(speaker_embedding, np.ndarray):
                    speaker_embedding = torch.from_numpy(speaker_embedding).to(self.device).float()
                if speaker_embedding.dim() == 1:
                    speaker_embedding = speaker_embedding.unsqueeze(0)
                mel_pred, duration_pred = self.tts_model(text_tensor, speaker_embedding=speaker_embedding)
            else:
                speaker_ids = torch.LongTensor([0]).to(self.device)
                mel_pred, duration_pred = self.tts_model(text_tensor, speaker_ids=speaker_ids)

            mel = mel_pred.squeeze(0)  # [mel_len, n_mels]

            # Vocoder: mel → waveform
            if self.vocoder is not None:
                audio = self.vocoder(mel.unsqueeze(0)).squeeze().cpu().numpy()
            else:
                audio = self._griffin_lim(mel.cpu().numpy(), sample_rate)

        latency = (time.time() - start) * 1000
        return {
            "audio": audio.astype(np.float32),
            "sample_rate": sample_rate,
            "duration_ms": len(audio) / sample_rate * 1000,
            "latency_ms": latency,
            "is_mock": False,
        }

    def _griffin_lim(self, mel: np.ndarray, sr: int, n_iter: int = 32) -> np.ndarray:
        """Simple Griffin-Lim vocoder fallback."""
        try:
            import torchaudio
            mel_tensor = torch.from_numpy(mel).T.unsqueeze(0)  # [1, n_mels, mel_len]
            inverse = torchaudio.transforms.InverseMelScale(
                n_stft=1024 // 2 + 1, n_mels=mel.shape[1], sample_rate=sr
            )
            spec = inverse(mel_tensor)
            gl = torchaudio.transforms.GriffinLim(
                n_fft=1024, n_iter=n_iter, hop_length=256
            )
            waveform = gl(spec).squeeze().numpy()
            return waveform
        except Exception:
            # Ultimate fallback: return silence
            duration = mel.shape[0] * 256 / sr
            return np.zeros(int(duration * sr), dtype=np.float32)
