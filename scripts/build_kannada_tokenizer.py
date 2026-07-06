"""Build Kannada character tokenizer from training transcripts."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr.tokenizer import KannadaCharTokenizer


TRAIN_CSV = "data/metadata/ciil_kannada_train.csv"
OUTPUT_PATH = "configs/kannada_char_tokenizer.json"


def main():
    df = pd.read_csv(TRAIN_CSV)
    tokenizer = KannadaCharTokenizer.build(df["transcript"].tolist())
    tokenizer.save(OUTPUT_PATH)

    print("Vocabulary size:", tokenizer.vocab_size)
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
