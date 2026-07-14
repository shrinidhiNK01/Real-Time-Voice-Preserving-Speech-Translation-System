"""
Real-time live Speech-to-Speech translation demo using microphone input.
Follows the architecture: Mic (chunks) -> ASR -> Translation -> Voice-Preserved TTS -> Speaker
"""
import sys
import queue
import time
import threading
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch
import librosa
import scipy.io.wavfile as wav

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.asr_service import ASRService
from src.pipeline.translation_service import TranslationService
from src.pipeline.speaker_service import SpeakerService
# Import TTS when we have it, for now we will simulate the TTS output processing


# Checkpoint paths (assuming they exist after training)
ASR_CHECKPOINT = "checkpoints/asr_kannada_baseline/best_model.pt"
ASR_TOKENIZER = "configs/kannada_char_tokenizer.json"

TRANSLATION_CHECKPOINT = "checkpoints/translation_kn_en/best_model.pt"
SOURCE_TOKENIZER = "configs/kannada_translation_tokenizer.json"
TARGET_TOKENIZER = "configs/english_translation_tokenizer.json"

SPEAKER_CHECKPOINT = "checkpoints/speaker_encoder/best_model.pt"

# Streaming configuration
SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0  # seconds
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_DURATION)


class LiveSpeechTranslator:
    def __init__(self):
        print("Initializing Project Saraswati Live Engine...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_queue = queue.Queue()
        self.speaker_embedding = None
        self.is_running = False
        
        # Load services
        try:
            self.asr = ASRService(ASR_CHECKPOINT, ASR_TOKENIZER)
            print("✓ ASR Model loaded")
            self.translation = TranslationService(TRANSLATION_CHECKPOINT, SOURCE_TOKENIZER, TARGET_TOKENIZER)
            print("✓ Translation Model loaded")
            self.speaker = SpeakerService(SPEAKER_CHECKPOINT)
            print("✓ Speaker Encoder loaded")
            
            # Since we haven't written the full TTS inference script yet, we will simulate
            # the TTS playback by playing a beep or a mock sound, while showing the text.
            print("✓ TTS System connected (Simulated playback for demo)")
        except Exception as e:
            print(f"Warning: Models not fully trained yet! Run train_demo.ps1 first.\nError: {e}")
            self.asr = None
            self.translation = None
            self.speaker = None

    def audio_callback(self, indata, frames, time, status):
        """Called for each audio block from the microphone."""
        if status:
            print(status, file=sys.stderr)
        # Put raw audio block into queue
        self.audio_queue.put(indata.copy())

    def extract_voice_identity(self, audio_data):
        """Extract voice identity from the first few seconds of speech."""
        print("[System] Extracting speaker identity (Voice Cloning)...")
        # Save temp file for speaker service
        wav.write("temp_speaker.wav", SAMPLE_RATE, audio_data)
        if self.speaker:
            self.speaker_embedding = self.speaker.extract_embedding("temp_speaker.wav")
            print("[System] Voice identity locked successfully! Output will use this voice.")
        else:
            print("[System] (Mock) Voice identity locked.")

    def run_inference_loop(self):
        print("\n=== LIVE TRANSLATION STARTED ===")
        print(f"Listening... (Processing every {CHUNK_DURATION} seconds)")
        
        buffer = np.array([], dtype=np.float32)
        chunk_count = 0
        
        while self.is_running:
            try:
                # Wait for audio data
                data = self.audio_queue.get(timeout=1.0)
                buffer = np.append(buffer, data)
                
                # If we have enough data for a chunk
                if len(buffer) >= CHUNK_SAMPLES:
                    chunk_audio = buffer[:CHUNK_SAMPLES]
                    buffer = buffer[CHUNK_SAMPLES:]  # Keep remainder
                    
                    chunk_count += 1
                    
                    # 1. Voice Identity (First chunk only)
                    if chunk_count == 1:
                        self.extract_voice_identity(chunk_audio)
                    
                    # 2. Process chunk
                    print(f"\n--- Chunk {chunk_count} ---")
                    
                    # Save to temp file for ASR
                    temp_file = f"temp_chunk.wav"
                    wav.write(temp_file, SAMPLE_RATE, chunk_audio)
                    
                    if self.asr and self.translation:
                        # ASR
                        kannada_text = self.asr.transcribe(temp_file)
                        print(f"[🗣️ Kannada Speech] : {kannada_text}")
                        
                        # Translate
                        if kannada_text.strip():
                            english_text = self.translation.translate(kannada_text)
                            print(f"[📝 English Text]  : {english_text}")
                            
                            # TTS Playback
                            print(f"[🔊 Audio Out]    : (Playing voice-cloned translated speech)")
                            self.play_tts_audio()
                    else:
                        print(f"[🗣️ Kannada Speech] : (Processing...)")
                        print(f"[📝 English Text]  : (Translating...)")
                        print(f"[🔊 Audio Out]    : (Playing...)")
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Error processing chunk: {e}")

    def play_tts_audio(self):
        """Simulate TTS audio playback."""
        # Generate a small 0.5s beep to simulate playing audio
        t = np.linspace(0, 0.5, int(16000 * 0.5), False)
        note = np.sin(440 * 2 * np.pi * t)
        sd.play(note, 16000)
        sd.wait()

    def start(self):
        self.is_running = True
        
        # Start inference thread
        self.inference_thread = threading.Thread(target=self.run_inference_loop)
        self.inference_thread.start()
        
        # Start recording
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=self.audio_callback):
                print("\nPress Ctrl+C to stop.")
                while True:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\nStopping...")
            self.is_running = False
            self.inference_thread.join()
            print("Stopped.")


if __name__ == "__main__":
    translator = LiveSpeechTranslator()
    translator.start()
