from pathlib import Path
import torch
import soundfile as sf
import numpy as np


def load_audio(path: str | Path):
    """Load an audio file and return (waveform, sample_rate)."""
    data, sample_rate = sf.read(str(path), dtype='float32')
    
    # Handle single channel / multi channel
    if data.ndim == 1:
        data = data[:, np.newaxis]
    
    # Convert to torch tensor with shape (channels, time)
    waveform = torch.from_numpy(data.T)
    return waveform, sample_rate


def save_audio(waveform: torch.Tensor, sample_rate: int, path: str | Path):
    """Save a waveform tensor to a WAV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert shape back to (time, channels) for soundfile
    data = waveform.cpu().numpy().T
    sf.write(str(output_path), data, sample_rate)
