# Project Saraswati — Dataset Documentation

## Dataset Requirements

### 1. ASR Dataset (Speech → Text)

**Purpose:** Train the speech recognition model.

| Field | Description |
|-------|-------------|
| audio_path | Path to raw audio file |
| transcript | Exact text spoken in the audio |
| speaker_id | Unique identifier for each speaker |
| language | Language code (kannada, hindi, english, tamil, telugu) |
| gender | Speaker gender (optional) |
| age_group | Age range (optional) |
| accent | Regional accent (optional) |

**Audio requirements:**
- Format: WAV
- Sample rate: 16,000 Hz (after preprocessing)
- Channels: Mono
- Duration: 0.5–30 seconds per utterance
- Clean, minimal background noise

### 2. Translation Dataset (Text → Text)

**Purpose:** Train the Kannada ↔ English translation model.

| Field | Description |
|-------|-------------|
| source_text | Text in source language |
| target_text | Corresponding text in target language |
| source_language | Source language code |
| target_language | Target language code |

**Minimum for demo:** 5,000 sentence pairs
**Minimum for useful baseline:** 25,000–100,000 pairs

### 3. Speaker Dataset (Voice → Identity)

**Purpose:** Train the speaker encoder for voice identity extraction.

| Field | Description |
|-------|-------------|
| processed_audio_path | Path to preprocessed audio |
| speaker_id | Unique speaker identifier |

**Requirements:**
- 20+ speakers minimum
- 50+ recordings per speaker
- 2–10 seconds per recording

### 4. TTS Dataset (Text + Speaker → Speech)

**Purpose:** Train the text-to-speech model.

| Field | Description |
|-------|-------------|
| processed_audio_path | Path to 22050 Hz audio |
| transcript | Text content of the audio |
| speaker_id | Speaker identifier |
| language | Language code |

**Audio requirements:**
- Format: WAV
- Sample rate: 22,050 Hz
- Clean recording quality
- 30+ recordings per speaker

## Directory Structure

```
data/
├── raw/                          # Original untouched files
│   └── ciil_kannada/
│       ├── audio/
│       ├── transcripts/
│       └── original_metadata/
├── processed/                    # 16kHz mono for ASR
│   └── ciil_kannada/
│       └── wav_16k_mono/
├── processed_tts_22050/          # 22050Hz for TTS
├── metadata/                     # All CSV metadata files
│   ├── ciil_kannada_raw.csv
│   ├── ciil_kannada_validated.csv
│   ├── ciil_kannada_processed.csv
│   ├── ciil_kannada_train.csv
│   ├── ciil_kannada_val.csv
│   ├── ciil_kannada_test.csv
│   ├── kn_en_raw.csv
│   ├── kn_en_train.csv
│   ├── kn_en_val.csv
│   ├── kn_en_test.csv
│   ├── speaker_train.csv
│   ├── speaker_test.csv
│   ├── tts_kannada_train.csv
│   └── tts_kannada_val.csv
└── samples/                      # Test audio files
    └── input.wav
```

## Data Splits

All ASR splits are **speaker-disjoint**: no speaker appears in more than
one of train/validation/test. This prevents the model from memorizing
individual voices during evaluation.

- Train: 80%
- Validation: 10%
- Test: 10%

## Licensing

All data must be obtained with explicit permission for research use.
CIIL data licensing terms should be documented in `docs/data_license_notes.md`.
