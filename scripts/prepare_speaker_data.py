"""Prepare speaker encoder training data with speaker-disjoint split."""
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


INPUT_CSV = "data/metadata/ciil_kannada_processed.csv"
OUTPUT_DIR = Path("data/metadata")


def main():
    df = pd.read_csv(INPUT_CSV)

    required = {"processed_audio_path", "speaker_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Remove speakers with too few recordings
    counts = df["speaker_id"].value_counts()
    valid_speakers = counts[counts >= 10].index

    df = df[df["speaker_id"].isin(valid_speakers)].copy()

    # Speaker-disjoint split
    splitter = GroupShuffleSplit(n_splits=1, train_size=0.85, random_state=42)
    train_indices, test_indices = next(splitter.split(df, groups=df["speaker_id"]))

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "speaker_train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "speaker_test.csv", index=False)

    print("Train recordings:", len(train_df))
    print("Test recordings:", len(test_df))
    print("Train speakers:", train_df["speaker_id"].nunique())
    print("Test speakers:", test_df["speaker_id"].nunique())


if __name__ == "__main__":
    main()
