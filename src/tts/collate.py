import torch
from torch.nn.utils.rnn import pad_sequence


def tts_collate_fn(batch):
    """Collate function for TTS DataLoader with variable-length padding."""
    text_ids = [item["text_ids"] for item in batch]
    mels = [item["mel"] for item in batch]

    text_lengths = torch.tensor(
        [t.shape[0] for t in text_ids],
        dtype=torch.long,
    )
    mel_lengths = torch.tensor(
        [m.shape[0] for m in mels],
        dtype=torch.long,
    )

    padded_text_ids = pad_sequence(
        text_ids, batch_first=True, padding_value=0
    )
    padded_mels = pad_sequence(
        mels, batch_first=True, padding_value=0.0
    )

    speaker_ids = torch.stack(
        [item["speaker_id"] for item in batch]
    )

    return {
        "text_ids": padded_text_ids,
        "text_lengths": text_lengths,
        "mels": padded_mels,
        "mel_lengths": mel_lengths,
        "speaker_ids": speaker_ids,
        "texts": [item["text"] for item in batch],
    }
