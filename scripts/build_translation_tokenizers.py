"""Build separate Kannada and English tokenizers for translation."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.translation.tokenizer import CharTokenizer


TRAIN_CSV = "data/metadata/kn_en_train.csv"


def main():
    df = pd.read_csv(TRAIN_CSV)

    kannada_tokenizer = CharTokenizer.build(df["source_text"].tolist())
    english_tokenizer = CharTokenizer.build(df["target_text"].tolist())

    kannada_tokenizer.save("configs/kannada_translation_tokenizer.json")
    english_tokenizer.save("configs/english_translation_tokenizer.json")

    print("Kannada vocabulary:", kannada_tokenizer.vocab_size)
    print("English vocabulary:", english_tokenizer.vocab_size)


if __name__ == "__main__":
    main()
