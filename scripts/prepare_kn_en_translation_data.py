"""Prepare Kannada-English translation data: clean and split."""
from pathlib import Path
import random
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


INPUT_CSV = "data/metadata/kn_en_raw.csv"
OUTPUT_DIR = Path("data/metadata")
SEED = 42


def clean_text(text):
    return " ".join(str(text).strip().split())


def main():
    random.seed(SEED)

    df = pd.read_csv(INPUT_CSV)

    required = {"source_text", "target_text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["source_text"] = df["source_text"].apply(clean_text)
    df["target_text"] = df["target_text"].apply(clean_text)

    df = df[
        (df["source_text"] != "") &
        (df["target_text"] != "")
    ].copy()

    df = df.drop_duplicates(
        subset=["source_text", "target_text"]
    ).sample(frac=1, random_state=SEED).reset_index(drop=True)

    total = len(df)
    train_end = int(total * 0.80)
    val_end = int(total * 0.90)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    train_df.to_csv(OUTPUT_DIR / "kn_en_train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "kn_en_val.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "kn_en_test.csv", index=False)

    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))


if __name__ == "__main__":
    main()
