import torch
from torch.nn.utils.rnn import pad_sequence


def speaker_collate_fn(batch):
    """Collate function for speaker encoder DataLoader."""
    mels = [item["mel"] for item in batch]

    lengths = torch.tensor(
        [mel.shape[0] for mel in mels],
        dtype=torch.long,
    )

    padded_mels = pad_sequence(
        mels,
        batch_first=True,
        padding_value=0.0,
    )

    labels = torch.stack(
        [item["speaker_label"] for item in batch]
    )

    return {
        "mels": padded_mels,
        "lengths": lengths,
        "labels": labels,
        "speaker_ids": [item["speaker_id"] for item in batch],
        "audio_paths": [item["audio_path"] for item in batch],
    }
