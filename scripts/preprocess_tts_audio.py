"""Preprocess audio to 22050Hz for TTS training (separate from 16kHz ASR audio)."""
from pathlib import Path
import sys

import pandas as pd
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


INPUT_CSV = "data/metadata/ciil_kannada_processed.csv"
OUTPUT_CSV = "data/metadata/tts_kannada_all.csv"
OUTPUT_DIR = Path("data/processed_tts_22050")
TARGET_SAMPLE_RATE = 22050


def main():
    df = pd.read_csv(INPUT_CSV)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_rows = []

    for index, row in df.iterrows():
        input_path = Path(row["processed_audio_path"])

        waveform, sample_rate = torchaudio.load(str(input_path))

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sample_rate != TARGET_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE,
            )
            waveform = resampler(waveform)

        speaker_id = str(row["speaker_id"])
        output_path = OUTPUT_DIR / f"{speaker_id}_{index:06d}.wav"

        torchaudio.save(str(output_path), waveform, TARGET_SAMPLE_RATE)

        output_rows.append({
            "processed_audio_path": str(output_path),
            "transcript": str(row["transcript"]).strip(),
            "speaker_id": speaker_id,
            "language": "kannada",
        })

        if index % 100 == 0:
            print(f"Processed {index}/{len(df)}")

    output_df = pd.DataFrame(output_rows)
    output_df = output_df[output_df["transcript"] != ""]
    output_df.to_csv(OUTPUT_CSV, index=False)

    print("Saved:", OUTPUT_CSV)
    print("Total samples:", len(output_df))


if __name__ == "__main__":
    main()
