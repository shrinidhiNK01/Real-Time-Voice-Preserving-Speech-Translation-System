"""Train the speaker encoder model."""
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

from src.speaker.dataset import SpeakerDataset
from src.speaker.utils import speaker_collate_fn
from src.speaker.model import SpeakerEncoder


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    with open("configs/speaker_encoder.yaml", "r") as file:
        config = yaml.safe_load(file)

    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_dataset = SpeakerDataset(
        config["data"]["train_csv"],
        clip_seconds=config["data"]["clip_seconds"],
        sample_rate=config["data"]["sample_rate"],
        n_mels=config["data"]["n_mels"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        collate_fn=speaker_collate_fn,
    )

    model = SpeakerEncoder(
        n_mels=config["data"]["n_mels"],
        hidden_size=config["model"]["hidden_size"],
        embedding_size=config["model"]["embedding_size"],
        num_speakers=len(train_dataset.speaker_to_label),
        num_layers=config["model"]["num_layers"],
        dropout=config["model"]["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    criterion = nn.CrossEntropyLoss()

    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(config["training"]["log_dir"])

    best_loss = float("inf")

    for epoch in range(1, config["training"]["epochs"] + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in train_loader:
            mels = batch["mels"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            _, logits = model(mels, lengths)
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / max(len(train_loader), 1)
        train_accuracy = correct / max(total, 1)

        print(
            f"Epoch {epoch:02d} | "
            f"loss: {train_loss:.4f} | "
            f"train speaker accuracy: {train_accuracy:.4f}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("accuracy/train", train_accuracy, epoch)

        if train_loss < best_loss:
            best_loss = train_loss

            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "speaker_to_label": train_dataset.speaker_to_label,
                "best_train_loss": best_loss,
            }, checkpoint_dir / "best_model.pt")

    writer.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
