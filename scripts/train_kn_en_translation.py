"""Train Kannada->English Transformer translation model."""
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

from src.translation.tokenizer import CharTokenizer
from src.translation.dataset import TranslationDataset
from src.translation.collate import translation_collate_fn
from src.translation.model import TranslationTransformer
from src.translation.decode import create_causal_mask, greedy_decode
from src.translation.metrics import calculate_translation_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(dataset, batch_size, shuffle, source_pad_id, target_pad_id):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        collate_fn=lambda batch: translation_collate_fn(batch, source_pad_id, target_pad_id),
    )


def train_one_epoch(model, loader, optimizer, criterion, source_pad_id, target_pad_id, device):
    model.train()
    total_loss = 0.0

    for batch in loader:
        source_ids = batch["source_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        target_input_ids = target_ids[:, :-1]
        target_output_ids = target_ids[:, 1:]

        source_padding_mask = source_ids.eq(source_pad_id)
        target_padding_mask = target_input_ids.eq(target_pad_id)
        causal_mask = create_causal_mask(target_input_ids.size(1), device)

        optimizer.zero_grad()

        logits = model(
            source_ids=source_ids,
            target_input_ids=target_input_ids,
            source_padding_mask=source_padding_mask,
            target_padding_mask=target_padding_mask,
            target_causal_mask=causal_mask,
        )

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            target_output_ids.reshape(-1),
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(model, loader, criterion, source_pad_id, target_pad_id, target_tokenizer, device):
    model.eval()
    total_loss = 0.0
    predictions = []
    references = []

    for batch in loader:
        source_ids = batch["source_ids"].to(device)
        target_ids = batch["target_ids"].to(device)

        target_input_ids = target_ids[:, :-1]
        target_output_ids = target_ids[:, 1:]

        source_padding_mask = source_ids.eq(source_pad_id)
        target_padding_mask = target_input_ids.eq(target_pad_id)
        causal_mask = create_causal_mask(target_input_ids.size(1), device)

        logits = model(
            source_ids=source_ids,
            target_input_ids=target_input_ids,
            source_padding_mask=source_padding_mask,
            target_padding_mask=target_padding_mask,
            target_causal_mask=causal_mask,
        )

        loss = criterion(
            logits.reshape(-1, logits.size(-1)),
            target_output_ids.reshape(-1),
        )
        total_loss += loss.item()

        generated_ids = greedy_decode(
            model=model, source_ids=source_ids,
            source_pad_id=source_pad_id, target_tokenizer=target_tokenizer,
        )

        predictions.extend(target_tokenizer.decode(ids) for ids in generated_ids)
        references.extend(batch["target_texts"])

    metrics = calculate_translation_metrics(references, predictions)
    return total_loss / max(len(loader), 1), metrics, references, predictions


def main():
    with open("configs/translation_kn_en.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    set_seed(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    source_tokenizer = CharTokenizer.load(config["data"]["source_tokenizer_path"])
    target_tokenizer = CharTokenizer.load(config["data"]["target_tokenizer_path"])

    train_dataset = TranslationDataset(config["data"]["train_csv"], source_tokenizer, target_tokenizer)
    val_dataset = TranslationDataset(config["data"]["val_csv"], source_tokenizer, target_tokenizer)

    batch_size = config["training"]["batch_size"]

    train_loader = make_loader(train_dataset, batch_size, True, source_tokenizer.pad_id, target_tokenizer.pad_id)
    val_loader = make_loader(val_dataset, batch_size, False, source_tokenizer.pad_id, target_tokenizer.pad_id)

    model = TranslationTransformer(
        source_vocab_size=source_tokenizer.vocab_size,
        target_vocab_size=target_tokenizer.vocab_size,
        **config["model"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    criterion = nn.CrossEntropyLoss(ignore_index=target_tokenizer.pad_id)

    checkpoint_dir = Path(config["training"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(config["training"]["log_dir"])

    best_chrf = -1.0
    no_improvement_count = 0

    for epoch in range(1, config["training"]["epochs"] + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion,
            source_tokenizer.pad_id, target_tokenizer.pad_id, device,
        )

        val_loss, metrics, references, predictions = validate(
            model, val_loader, criterion,
            source_tokenizer.pad_id, target_tokenizer.pad_id,
            target_tokenizer, device,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"BLEU: {metrics['bleu']:.2f} | "
            f"chrF: {metrics['chrf']:.2f}"
        )

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", val_loss, epoch)
        writer.add_scalar("bleu/validation", metrics["bleu"], epoch)
        writer.add_scalar("chrf/validation", metrics["chrf"], epoch)

        if metrics["chrf"] > best_chrf:
            best_chrf = metrics["chrf"]
            no_improvement_count = 0

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "best_chrf": best_chrf,
            }, checkpoint_dir / "best_model.pt")

            with open(checkpoint_dir / "validation_examples.txt", "w", encoding="utf-8") as f:
                for ref, pred in zip(references[:30], predictions[:30]):
                    f.write(f"TRUE: {ref}\nPRED: {pred}\n\n")
        else:
            no_improvement_count += 1

        if no_improvement_count >= config["training"]["early_stopping_patience"]:
            print("Early stopping: validation chrF stopped improving.")
            break

    writer.close()
    print("Training complete. Best chrF:", best_chrf)


if __name__ == "__main__":
    main()
