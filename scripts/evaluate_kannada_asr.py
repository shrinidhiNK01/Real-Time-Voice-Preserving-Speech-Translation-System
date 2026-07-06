"""Evaluate ASR model on the test set and save results."""
from pathlib import Path
import json
import sys

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr.tokenizer import KannadaCharTokenizer
from src.asr.dataset import KannadaASRDataset
from src.asr.collate import asr_collate_fn
from src.asr.model import KannadaCTCASR
from src.asr.evaluate import evaluate_asr_model


CONFIG_PATH = "configs/asr_robust.yaml"
CHECKPOINT_PATH = "checkpoints/asr_kannada_robust/best_model.pt"
OUTPUT_PATH = "outputs/asr_kannada_test_results.json"


def main():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = KannadaCharTokenizer.load(config["data"]["tokenizer_path"])

    test_dataset = KannadaASRDataset(
        config["data"]["test_csv"], tokenizer, training=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        collate_fn=asr_collate_fn,
    )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model_config = checkpoint["config"]["model"]

    model = KannadaCTCASR(
        n_mels=model_config["n_mels"],
        vocab_size=tokenizer.vocab_size,
        hidden_size=model_config["hidden_size"],
        num_lstm_layers=model_config["num_lstm_layers"],
        dropout=model_config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)

    results = evaluate_asr_model(model, test_loader, criterion, tokenizer, device)

    Path("outputs").mkdir(exist_ok=True)

    serializable = {
        "loss": results["loss"],
        "wer": results["wer"],
        "cer": results["cer"],
        "examples": [
            {"reference": ref, "prediction": pred}
            for ref, pred in zip(results["references"][:100], results["predictions"][:100])
        ],
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(serializable, file, ensure_ascii=False, indent=2)

    print("Test loss:", results["loss"])
    print("Test WER:", results["wer"])
    print("Test CER:", results["cer"])
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
