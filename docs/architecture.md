# Project Saraswati — Architecture

## System Overview

Project Saraswati is an end-to-end speech-to-speech translation system
for Indian languages with speaker identity preservation.

## Pipeline Architecture

```
Input Audio (Kannada/Hindi/English/Tamil/Telugu)
        │
        ▼
┌─────────────────────┐
│  Audio Preprocessing │ ← 16kHz mono, peak-normalized
│  (src/audio/)        │
└─────────┬───────────┘
          │
    ┌─────┴─────────────────────────┐
    │                               │
    ▼                               ▼
┌───────────────┐          ┌──────────────────┐
│  ASR Model    │          │ Speaker Encoder  │
│  (src/asr/)   │          │ (src/speaker/)   │
│  Speech→Text  │          │ Audio→Embedding  │
└───────┬───────┘          └────────┬─────────┘
        │                           │
        ▼                           │
┌───────────────────┐               │
│ Translation Model │               │
│ (src/translation/)│               │
│ Kn Text→En Text   │               │
└───────┬───────────┘               │
        │                           │
        ▼                           ▼
┌──────────────────────────────────────┐
│     Speaker-Conditioned TTS          │
│     (src/tts/)                       │
│     English Text + Speaker Embedding │
│              → English Speech        │
└──────────────────────────────────────┘
        │
        ▼
   Output Audio
   (Same Speaker Voice)
```

## Module Details

### 1. Audio Processing (src/audio/)
- Load/save WAV files (io.py)
- Mono conversion, resampling to 16kHz, peak normalization (preprocess.py)
- Log mel spectrogram extraction, 80 bins (features.py)

### 2. ASR (src/asr/)
- Architecture: Conv1D + BiLSTM + CTC
- Tokenizer: Character-level Kannada
- Training: CTC loss, SpecAugment, audio augmentation
- Evaluation: WER, CER

### 3. Translation (src/translation/)
- Architecture: Transformer encoder-decoder
- Tokenizer: Character-level (separate for source/target)
- Training: Cross-entropy with teacher forcing
- Evaluation: BLEU, chrF

### 4. Speaker Encoder (src/speaker/)
- Architecture: BiLSTM + linear projection
- Output: 256-dimensional L2-normalized embedding
- Training: Speaker classification loss
- Evaluation: Cosine similarity

### 5. TTS (src/tts/)
- Architecture: Transformer-based non-autoregressive
- Conditioning: Speaker embedding + text
- Output: Mel spectrogram
- Vocoder: Required for waveform generation

### 6. Pipeline (src/pipeline/)
- Orchestrates all modules end-to-end
- Service wrappers for each model
- JSON result logging

## Technology Stack

| Component       | Technology        |
|----------------|-------------------|
| ML Framework   | PyTorch           |
| Audio          | TorchAudio        |
| Backend        | FastAPI (planned)  |
| Frontend       | Next.js (planned)  |
| Evaluation     | jiwer, sacrebleu  |
| Monitoring     | TensorBoard       |
| Version Control| Git               |

## Supported Languages (Target)
- Kannada (primary)
- Hindi
- English
- Tamil
- Telugu
