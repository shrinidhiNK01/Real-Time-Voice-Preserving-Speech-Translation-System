"""Extract a speaker embedding from any audio file."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio
from src.audio.preprocess import standardize_audio
from src.audio.features import create_mel_spectrogram
from src.speaker.model import SpeakerEncoder


AUDIO_PATH = "data/samples/input.wav"
CHECKPOINT_PATH = "checkpoints/speaker_encoder/best_model.pt"
OUTPUT_PATH = "outputs/speaker_embedding.pt"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = checkpoint["config"]

    model = SpeakerEncoder(
        n_mels=config["data"]["n_mels"],
        hidden_size=config["model"]["hidden_size"],
        embedding_size=config["model"]["embedding_size"],
        num_speakers=len(checkpoint["speaker_to_label"]),
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    waveform, sample_rate = load_audio(AUDIO_PATH)
    waveform, sample_rate = standardize_audio(waveform, sample_rate)

    mel = create_mel_spectrogram(
        waveform, sample_rate=sample_rate, n_mels=config["data"]["n_mels"],
    )

    mel = mel.squeeze(0).transpose(0, 1).unsqueeze(0).to(device)
    lengths = torch.tensor([mel.shape[1]], device=device)

    with torch.no_grad():
        embedding, _ = model(mel, lengths)

    Path("outputs").mkdir(exist_ok=True)
    torch.save(embedding.cpu(), OUTPUT_PATH)

    print("Embedding shape:", tuple(embedding.shape))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
