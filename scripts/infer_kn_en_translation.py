"""Interactive Kannada->English translation inference."""
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.translation.tokenizer import CharTokenizer
from src.translation.model import TranslationTransformer
from src.translation.decode import greedy_decode


CONFIG_PATH = "configs/translation_kn_en.yaml"
CHECKPOINT_PATH = "checkpoints/translation_kn_en/best_model.pt"


def main():
    source_text = input("Enter Kannada text: ").strip()

    if not source_text:
        raise ValueError("Input text cannot be empty.")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    source_tokenizer = CharTokenizer.load(config["data"]["source_tokenizer_path"])
    target_tokenizer = CharTokenizer.load(config["data"]["target_tokenizer_path"])

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    model = TranslationTransformer(
        source_vocab_size=source_tokenizer.vocab_size,
        target_vocab_size=target_tokenizer.vocab_size,
        **checkpoint["config"]["model"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    source_ids = source_tokenizer.encode(source_text, add_bos=True, add_eos=True)
    source_tensor = torch.tensor([source_ids], dtype=torch.long, device=device)

    output_ids = greedy_decode(
        model=model, source_ids=source_tensor,
        source_pad_id=source_tokenizer.pad_id, target_tokenizer=target_tokenizer,
    )[0]

    translation = target_tokenizer.decode(output_ids)

    print("\nKannada:", source_text)
    print("English:", translation)


if __name__ == "__main__":
    main()
