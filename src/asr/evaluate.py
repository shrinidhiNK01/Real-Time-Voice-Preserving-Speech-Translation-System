import torch

from src.asr.decode import ctc_greedy_decode
from src.asr.metrics import calculate_asr_metrics


@torch.no_grad()
def evaluate_asr_model(model, loader, criterion, tokenizer, device):
    """Run full evaluation on a data loader and return loss + metrics + examples."""
    model.eval()

    total_loss = 0.0
    references = []
    predictions = []

    for batch in loader:
        mels = batch["mels"].to(device)
        tokens = batch["tokens"].to(device)
        mel_lengths = batch["mel_lengths"].to(device)
        token_lengths = batch["token_lengths"].to(device)

        logits = model(mels)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)

        targets = torch.cat([
            tokens[index, :length]
            for index, length in enumerate(token_lengths.tolist())
        ])

        loss = criterion(
            log_probs,
            targets,
            mel_lengths,
            token_lengths,
        )

        total_loss += loss.item()
        predictions.extend(ctc_greedy_decode(logits, tokenizer))
        references.extend(batch["transcripts"])

    metrics = calculate_asr_metrics(references, predictions)

    return {
        "loss": total_loss / max(len(loader), 1),
        "wer": metrics["wer"],
        "cer": metrics["cer"],
        "references": references,
        "predictions": predictions,
    }
