import torch
from torch.nn.utils.rnn import pad_sequence


def asr_collate_fn(batch):
    """
    Collate function for ASR DataLoader.
    Pads mel spectrograms and token sequences to equal length within a batch.
    """
    mels = [item["mel"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    mel_lengths = torch.tensor(
        [mel.shape[0] for mel in mels],
        dtype=torch.long,
    )
    token_lengths = torch.tensor(
        [tok.shape[0] for tok in tokens],
        dtype=torch.long,
    )

    padded_mels = pad_sequence(mels, batch_first=True, padding_value=0.0)
    padded_tokens = pad_sequence(tokens, batch_first=True, padding_value=0)

    return {
        "mels": padded_mels,
        "tokens": padded_tokens,
        "mel_lengths": mel_lengths,
        "token_lengths": token_lengths,
        "transcripts": [item["transcript"] for item in batch],
        "speaker_ids": [item["speaker_id"] for item in batch],
    }
