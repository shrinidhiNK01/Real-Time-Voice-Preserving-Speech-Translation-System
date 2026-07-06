"""Split CIIL dataset into train/val/test with no speaker overlap."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.split import create_speaker_disjoint_splits


train_df, val_df, test_df = create_speaker_disjoint_splits(
    input_csv="data/metadata/ciil_kannada_processed.csv",
    train_csv="data/metadata/ciil_kannada_train.csv",
    val_csv="data/metadata/ciil_kannada_val.csv",
    test_csv="data/metadata/ciil_kannada_test.csv",
)

print("Train samples:", len(train_df))
print("Validation samples:", len(val_df))
print("Test samples:", len(test_df))

print("Train speakers:", train_df["speaker_id"].nunique())
print("Validation speakers:", val_df["speaker_id"].nunique())
print("Test speakers:", test_df["speaker_id"].nunique())
