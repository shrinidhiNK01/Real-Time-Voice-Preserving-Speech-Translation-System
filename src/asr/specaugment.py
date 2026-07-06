import random
import torch


def apply_spec_augment(
    mel: torch.Tensor,
    num_freq_masks: int = 2,
    max_freq_mask_width: int = 10,
    num_time_masks: int = 2,
    max_time_mask_width: int = 30,
) -> torch.Tensor:
    """
    Apply SpecAugment masking to a mel spectrogram.
    mel shape: [time_frames, n_mels]
    """
    augmented = mel.clone()
    time_steps, n_mels = augmented.shape

    for _ in range(num_freq_masks):
        width = random.randint(0, min(max_freq_mask_width, n_mels))
        if width == 0:
            continue
        start = random.randint(0, n_mels - width)
        augmented[:, start:start + width] = 0.0

    for _ in range(num_time_masks):
        width = random.randint(0, min(max_time_mask_width, time_steps))
        if width == 0:
            continue
        start = random.randint(0, time_steps - width)
        augmented[start:start + width, :] = 0.0

    return augmented
