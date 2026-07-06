from jiwer import wer, cer


def calculate_asr_metrics(references, predictions):
    """Calculate Word Error Rate and Character Error Rate."""
    # Filter out empty references to avoid division errors
    valid_pairs = [
        (ref, pred)
        for ref, pred in zip(references, predictions)
        if ref.strip()
    ]

    if not valid_pairs:
        return {"wer": 1.0, "cer": 1.0}

    refs = [pair[0] for pair in valid_pairs]
    preds = [pair[1] for pair in valid_pairs]

    return {
        "wer": wer(refs, preds),
        "cer": cer(refs, preds),
    }
