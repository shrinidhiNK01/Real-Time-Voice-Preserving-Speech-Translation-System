import torch
import torchaudio


TARGET_SAMPLE_RATE = 16_000


def convert_to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Convert a multi-channel waveform to mono by averaging channels."""
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def resample_audio(
    waveform: torch.Tensor,
    original_sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> torch.Tensor:
    """Resample audio to the target sample rate."""
    if original_sample_rate == target_sample_rate:
        return waveform

    resampler = torchaudio.transforms.Resample(
        orig_freq=original_sample_rate,
        new_freq=target_sample_rate,
    )
    return resampler(waveform)


def peak_normalize(waveform: torch.Tensor) -> torch.Tensor:
    """Normalize waveform so peak amplitude is 0.95."""
    peak = waveform.abs().max()

    if peak == 0:
        return waveform

    return waveform / peak * 0.95


def standardize_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
):
    """Convert to mono, resample, and normalize audio."""
    waveform = convert_to_mono(waveform)
    waveform = resample_audio(waveform, sample_rate, target_sample_rate)
    waveform = peak_normalize(waveform)
    return waveform, target_sample_rate
