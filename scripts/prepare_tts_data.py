"""Build TTS tokenizer and prepare TTS train/val splits."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tts.tokenizer import TTSTokenizer


INPUT_CSV = "data/metadata/tts_kannada_all.csv"


def main():
    df = pd.read_csv(INPUT_CSV)

    # Filter quality
    df = df[df["transcript"].str.strip() != ""].copy()

    # Build tokenizer
    tokenizer = TTSTokenizer.build(df["transcript"].tolist())
    tokenizer.save("configs/kannada_tts_tokenizer.json")
    print("TTS vocabulary size:", tokenizer.vocab_size)

    # Split
    train_df, val_df = train_test_split(
        df, test_size=0.05, random_state=42,
        stratify=df["speaker_id"] if df["speaker_id"].nunique() > 1 else None,
    )

    train_df.to_csv("data/metadata/tts_kannada_train.csv", index=False)
    val_df.to_csv("data/metadata/tts_kannada_val.csv", index=False)

    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Speakers:", df["speaker_id"].nunique())


if __name__ == "__main__":
    main()
