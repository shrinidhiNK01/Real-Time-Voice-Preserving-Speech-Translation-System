"""Validate CIIL Kannada dataset: check audio files, transcripts, durations."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.validation import validate_dataset


INPUT_CSV = "data/metadata/ciil_kannada_raw.csv"
OUTPUT_CSV = "data/metadata/ciil_kannada_validated.csv"

df = validate_dataset(INPUT_CSV, OUTPUT_CSV)

valid_count = int(df["is_valid"].sum())
invalid_count = len(df) - valid_count

print("\nDataset validation complete")
print("Total samples:", len(df))
print("Valid samples:", valid_count)
print("Invalid samples:", invalid_count)
print("Saved:", OUTPUT_CSV)

if invalid_count > 0:
    print("\nInvalid sample reasons:")
    print(df.loc[~df["is_valid"], "error_reason"].value_counts())
