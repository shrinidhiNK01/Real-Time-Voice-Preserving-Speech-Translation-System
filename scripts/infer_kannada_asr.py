"""Run inference on a single audio file using the trained ASR model."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio
from src.audio.preprocess import standardize_audio
from src.audio.features import create_mel_spectrogram
from src.asr.tokenizer import KannadaCharTokenizer
from src.asr.model import KannadaCTCASR
from src.asr.decode import ctc_greedy_decode


AUDIO_PATH = "data/samples/input.wav"
CHECKPOINT_PATH = "checkpoints/asr_kannada_baseline/best_model.pt"
TOKENIZER_PATH = "configs/kannada_char_tokenizer.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = KannadaCharTokenizer.load(TOKENIZER_PATH)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    model_config = checkpoint["config"]["model"]

    model = KannadaCTCASR(
        n_mels=model_config["n_mels"],
        vocab_size=tokenizer.vocab_size,
        hidden_size=model_config["hidden_size"],
        num_lstm_layers=model_config["num_lstm_layers"],
        dropout=model_config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    waveform, sample_rate = load_audio(AUDIO_PATH)
    waveform, sample_rate = standardize_audio(waveform, sample_rate)

    mel = create_mel_spectrogram(waveform, sample_rate)
    mel = mel.squeeze(0).transpose(0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(mel)

    prediction = ctc_greedy_decode(logits, tokenizer)[0]

    print("Predicted Kannada text:")
    print(prediction)


if __name__ == "__main__":
    main()
