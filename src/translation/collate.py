import torch
from torch.nn.utils.rnn import pad_sequence


def translation_collate_fn(batch, source_pad_id, target_pad_id):
    """Collate translation batches with padding."""
    source_ids = [item["source_ids"] for item in batch]
    target_ids = [item["target_ids"] for item in batch]

    return {
        "source_ids": pad_sequence(
            source_ids,
            batch_first=True,
            padding_value=source_pad_id,
        ),
        "target_ids": pad_sequence(
            target_ids,
            batch_first=True,
            padding_value=target_pad_id,
        ),
        "source_texts": [item["source_text"] for item in batch],
        "target_texts": [item["target_text"] for item in batch],
    }
