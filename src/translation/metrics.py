import sacrebleu


def calculate_translation_metrics(references, predictions):
    """
    Calculate BLEU and chrF translation quality metrics.
    references: list[str]
    predictions: list[str]
    """
    # Filter empty references
    valid_pairs = [
        (ref, pred)
        for ref, pred in zip(references, predictions)
        if ref.strip()
    ]

    if not valid_pairs:
        return {"bleu": 0.0, "chrf": 0.0}

    refs = [pair[0] for pair in valid_pairs]
    preds = [pair[1] for pair in valid_pairs]

    bleu = sacrebleu.corpus_bleu(
        preds,
        [refs],
    ).score

    chrf = sacrebleu.corpus_chrf(
        preds,
        [refs],
    ).score

    return {
        "bleu": bleu,
        "chrf": chrf,
    }
