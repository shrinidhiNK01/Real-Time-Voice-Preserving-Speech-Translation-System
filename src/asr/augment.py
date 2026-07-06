import random
import torch


def add_gaussian_noise(
    waveform: torch.Tensor,
    min_noise_std: float = 0.001,
    max_noise_std: float = 0.01,
) -> torch.Tensor:
    """Add random Gaussian noise to a waveform."""
    noise_std = random.uniform(min_noise_std, max_noise_std)
    noise = torch.randn_like(waveform) * noise_std
    return torch.clamp(waveform + noise, -1.0, 1.0)


def random_gain(
    waveform: torch.Tensor,
    min_gain: float = 0.7,
    max_gain: float = 1.2,
) -> torch.Tensor:
    """Apply random volume gain to a waveform."""
    gain = random.uniform(min_gain, max_gain)
    return torch.clamp(waveform * gain, -1.0, 1.0)


def augment_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Apply random augmentation to a waveform during training."""
    if random.random() < 0.5:
        waveform = add_gaussian_noise(waveform)

    if random.random() < 0.5:
        waveform = random_gain(waveform)

    return waveform
