"""Generate mock dataset so we can run and visualize the training pipeline without downloading 100GB of real data."""
import os
from pathlib import Path
import random
import math
import wave
import struct

import pandas as pd


def create_fake_wav(path, sample_rate, duration=1.0, freq=440.0):
    """Generate a fake sine wave audio file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    n_samples = int(sample_rate * duration)
    
    with wave.open(str(path), 'w') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        
        for i in range(n_samples):
            value = int(32767.0 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            data = struct.pack('<h', value)
            wav_file.writeframesraw(data)


def main():
    print("Generating synthetic data for training demonstration...")
    
    # 1. Create Audio Data
    audio_dir_16k = Path("data/processed/ciil_kannada/wav_16k_mono")
    audio_dir_22k = Path("data/processed_tts_22050")
    
    speakers = ["speaker_01", "speaker_02", "speaker_03"]
    transcripts = [
        "ನಮಸ್ಕಾರ", "ಹೇಗಿದ್ದೀರಿ", "ಇದು ಒಂದು ಪರೀಕ್ಷೆ", "ನಾವು ಕಲಿಯುತ್ತಿದ್ದೇವೆ", 
        "ಕನ್ನಡ ಭಾಷೆ", "ಶುಭೋದಯ", "ಧನ್ಯವಾದಗಳು", "ಬನ್ನಿ ಹೋಗೋಣ", "ಮಳೆ ಬರುತ್ತಿದೆ", "ಊಟ ಆಯ್ತಾ"
    ]
    english_translations = [
        "Hello", "How are you", "This is a test", "We are learning",
        "Kannada language", "Good morning", "Thank you", "Let's go", "It is raining", "Had lunch"
    ]
    
    asr_data = []
    tts_data = []
    translation_data = []
    speaker_data = []
    
    for i in range(50):
        speaker = random.choice(speakers)
        text_idx = random.randint(0, len(transcripts)-1)
        text = transcripts[text_idx]
        english = english_translations[text_idx]
        
        # ASR/Speaker 16kHz audio
        path_16k = audio_dir_16k / f"{speaker}_{i:04d}.wav"
        create_fake_wav(path_16k, 16000, duration=random.uniform(1.0, 3.0), freq=random.uniform(200, 800))
        
        asr_data.append({
            "processed_audio_path": str(path_16k),
            "transcript": text,
            "speaker_id": speaker
        })
        speaker_data.append({
            "processed_audio_path": str(path_16k),
            "speaker_id": speaker
        })
        
        # TTS 22050Hz audio
        path_22k = audio_dir_22k / f"{speaker}_{i:04d}.wav"
        create_fake_wav(path_22k, 22050, duration=random.uniform(1.0, 3.0), freq=random.uniform(200, 800))
        
        tts_data.append({
            "processed_audio_path": str(path_22k),
            "transcript": text,
            "speaker_id": speaker
        })
        
    for i in range(200):
        text_idx = random.randint(0, len(transcripts)-1)
        translation_data.append({
            "source_text": transcripts[text_idx],
            "target_text": english_translations[text_idx]
        })
        
    # Save Metadata
    Path("data/metadata").mkdir(parents=True, exist_ok=True)
    
    # ASR Data
    df_asr = pd.DataFrame(asr_data)
    df_asr.iloc[:40].to_csv("data/metadata/ciil_kannada_train.csv", index=False)
    df_asr.iloc[40:45].to_csv("data/metadata/ciil_kannada_val.csv", index=False)
    df_asr.iloc[45:].to_csv("data/metadata/ciil_kannada_test.csv", index=False)
    
    # Speaker Data
    df_speaker = pd.DataFrame(speaker_data)
    df_speaker.iloc[:40].to_csv("data/metadata/speaker_train.csv", index=False)
    df_speaker.iloc[40:].to_csv("data/metadata/speaker_test.csv", index=False)
    
    # TTS Data
    df_tts = pd.DataFrame(tts_data)
    df_tts.to_csv("data/metadata/tts_kannada_all.csv", index=False)
    df_tts.iloc[:40].to_csv("data/metadata/tts_kannada_train.csv", index=False)
    df_tts.iloc[40:].to_csv("data/metadata/tts_kannada_val.csv", index=False)
    
    # Translation Data
    df_trans = pd.DataFrame(translation_data)
    df_trans.iloc[:160].to_csv("data/metadata/kn_en_train.csv", index=False)
    df_trans.iloc[160:180].to_csv("data/metadata/kn_en_val.csv", index=False)
    df_trans.iloc[180:].to_csv("data/metadata/kn_en_test.csv", index=False)
    
    print("Mock dataset generated successfully!")


if __name__ == "__main__":
    main()
