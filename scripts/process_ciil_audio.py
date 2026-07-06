"""Process all valid CIIL audio files to 16kHz mono WAV."""
from pathlib import Path
import sys

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio.io import load_audio, save_audio
from src.audio.preprocess import standardize_audio


INPUT_CSV = "data/metadata/ciil_kannada_validated.csv"
OUTPUT_DIRECTORY = Path("data/processed/ciil_kannada/wav_16k_mono")
OUTPUT_CSV = "data/metadata/ciil_kannada_processed.csv"


def main():
    df = pd.read_csv(INPUT_CSV)
    df = df[df["is_valid"] == True].copy()

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    processed_paths = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        input_path = Path(row["audio_path"])

        output_filename = f"{input_path.stem}.wav"
        output_path = OUTPUT_DIRECTORY / output_filename

        waveform, sample_rate = load_audio(input_path)
        waveform, sample_rate = standardize_audio(waveform, sample_rate)

        save_audio(waveform, sample_rate, output_path)
        processed_paths.append(str(output_path))

    df["processed_audio_path"] = processed_paths
    df.to_csv(OUTPUT_CSV, index=False)

    print("Saved processed metadata:", OUTPUT_CSV)
    print("Processed audio directory:", OUTPUT_DIRECTORY)


if __name__ == "__main__":
    main()
