import torch
import torchaudio


def create_mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int = 16_000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> torch.Tensor:
    """
    Create a log-mel spectrogram from a waveform.
    
    Input:  waveform [channels, samples]
    Output: log_mel  [channels, n_mels, time_frames]
    """
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )

    mel = mel_transform(waveform)
    log_mel = torch.log(mel + 1e-9)

    return log_mel
