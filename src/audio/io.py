from pathlib import Path
import torch
import torchaudio


def load_audio(path: str | Path):
    """Load an audio file and return (waveform, sample_rate)."""
    waveform, sample_rate = torchaudio.load(str(path))
    return waveform, sample_rate


def save_audio(waveform: torch.Tensor, sample_rate: int, path: str | Path):
    """Save a waveform tensor to a WAV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), waveform, sample_rate)
