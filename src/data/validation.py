from pathlib import Path
import pandas as pd
import torchaudio
from tqdm import tqdm

from src.data.text_normalization import normalize_kannada_text


REQUIRED_COLUMNS = [
    "audio_path",
    "transcript",
    "speaker_id",
    "language",
]


def validate_dataset(input_csv: str, output_csv: str) -> pd.DataFrame:
    """
    Validate every row of a speech dataset CSV.
    Checks: file existence, transcript, audio readability, duration, silence.
    """
    df = pd.read_csv(input_csv)

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    validated_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Validating audio"):
        audio_path = Path(str(row["audio_path"]))
        transcript = normalize_kannada_text(row["transcript"])

        is_valid = True
        error_reason = ""

        if not audio_path.exists():
            is_valid = False
            error_reason = "audio_file_not_found"

        elif not transcript:
            is_valid = False
            error_reason = "empty_transcript"

        else:
            try:
                waveform, sample_rate = torchaudio.load(str(audio_path))
                duration_seconds = waveform.shape[1] / sample_rate

                if duration_seconds < 0.5:
                    is_valid = False
                    error_reason = "audio_too_short"

                elif duration_seconds > 30:
                    is_valid = False
                    error_reason = "audio_too_long"

                elif waveform.abs().max().item() < 0.001:
                    is_valid = False
                    error_reason = "near_silent_audio"

            except Exception as error:
                is_valid = False
                error_reason = f"audio_read_error: {type(error).__name__}"

        result = row.to_dict()
        result["transcript"] = transcript
        result["is_valid"] = is_valid
        result["error_reason"] = error_reason

        if is_valid:
            result["sample_rate"] = sample_rate
            result["duration_seconds"] = round(duration_seconds, 3)
            result["channels"] = waveform.shape[0]
        else:
            result["sample_rate"] = None
            result["duration_seconds"] = None
            result["channels"] = None

        validated_rows.append(result)

    output_df = pd.DataFrame(validated_rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_csv, index=False)

    return output_df
