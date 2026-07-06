"""Train Kannada CTC ASR model with augmentation and checkpointing."""
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr.tokenizer import KannadaCharTokenizer
from src.asr.dataset import KannadaASRDataset
from src.asr.collate import asr_collate_fn
from src.asr.model import KannadaCTCASR
from src.asr.decode import ctc_greedy_decode
from src.asr.metrics import calculate_asr_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def flatten_targets(tokens, token_lengths):
    return torch.cat([
        tokens[index, :length]
        for index, length in enumerate(token_lengths.tolist())
    ])


@torch.no_grad()
def validate(model, loader, criterion, tokenizer, device):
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
        targets = flatten_targets(tokens, token_lengths)

        loss = criterion(log_probs, targets, mel_lengths, token_lengths)
        total_loss += loss.item()

        predictions.extend(ctc_greedy_decode(logits, tokenizer))
        references.extend(batch["transcripts"])

    metrics = calculate_asr_metrics(references, predictions)
    return total_loss / max(len(loader), 1), metrics, references, predictions


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/asr_baseline.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Config:", config_path)

    tokenizer = KannadaCharTokenizer.load(config["data"]["tokenizer_path"])

    train_dataset = KannadaASRDataset(
        config["data"]["train_csv"], tokenizer, training=True,
    )
    val_dataset = KannadaASRDataset(
        config["data"]["val_csv"], tokenizer, training=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"]["num_workers"],
        collate_fn=asr_collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["training"]["num_workers"],
        collate_fn=asr_collate_fn,
    )

    model = KannadaCTCASR(
        n_mels=config["model"]["n_mels"],
        vocab_size=tokenizer.vocab_size,
        hidden_size=config["model"]["hidden_size"],
        num_lstm_layers=config["model"]["num_lstm_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"].get("weight_decay", 0.0),
    )

    criterion = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)

    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(config["training"]["log_dir"])

    best_val_cer = float("inf")
    no_improvement_count = 0
    start_epoch = 1

    # Resume from checkpoint if specified
    resume_path = config["training"].get("resume_checkpoint")
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_val_cer = checkpoint.get("best_val_cer", float("inf"))
        start_epoch = checkpoint.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, config["training"]["epochs"] + 1):
        model.train()
        total_train_loss = 0.0

        for batch in train_loader:
            mels = batch["mels"].to(device)
            tokens = batch["tokens"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            token_lengths = batch["token_lengths"].to(device)

            optimizer.zero_grad()

            logits = model(mels)
            log_probs = logits.log_softmax(dim=-1).transpose(0, 1)
            targets = flatten_targets(tokens, token_lengths)

            loss = criterion(log_probs, targets, mel_lengths, token_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_train_loss += loss.item()

        train_loss = total_train_loss / max(len(train_loader), 1)

        val_loss, metrics, references, predictions = validate(
            model, val_loader, criterion, tokenizer, device
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val CER: {metrics['cer']:.4f} | "
            f"val WER: {metrics['wer']:.4f}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)
        writer.add_scalar("cer/validation", metrics["cer"], epoch)
        writer.add_scalar("wer/validation", metrics["wer"], epoch)

        if metrics["cer"] < best_val_cer:
            best_val_cer = metrics["cer"]
            no_improvement_count = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "vocab_size": tokenizer.vocab_size,
                "best_val_cer": best_val_cer,
            }, checkpoint_dir / "best_model.pt")

            with open(checkpoint_dir / "validation_examples.txt", "w", encoding="utf-8") as f:
                for ref, pred in zip(references[:20], predictions[:20]):
                    f.write(f"TRUE: {ref}\nPRED: {pred}\n\n")
        else:
            no_improvement_count += 1

        patience = config["training"].get("early_stopping_patience", 999)
        if no_improvement_count >= patience:
            print("Early stopping: validation CER stopped improving.")
            break

    writer.close()
    print("Training complete. Best CER:", best_val_cer)


if __name__ == "__main__":
    main()
