"""
Project Saraswati — Data Preparation Pipeline
Validates, normalizes, and prepares audio datasets for ASR/TTS training.
"""
import os
import json
import argparse
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Optional

@dataclass
class AudioMeta:
    audio_path: str
    transcript: str
    language: str  # kn, hi, en, ta, te
    speaker_id: str
    duration_seconds: float
    sample_rate: int
    recording_quality: str  # high, medium, low
    consent_reference: str
    dataset_source: str
    split: str  # train, val, test

def validate_audio_file(path: str) -> dict:
    """Validate an audio file exists and has basic properties."""
    result = {"valid": False, "path": path, "errors": []}
    if not os.path.exists(path):
        result["errors"].append("File not found")
        return result
    size = os.path.getsize(path)
    if size < 1000:
        result["errors"].append(f"File too small: {size} bytes")
        return result
    if size > 100_000_000:
        result["errors"].append(f"File too large: {size} bytes")
        return result
    ext = Path(path).suffix.lower()
    if ext not in {'.wav', '.flac', '.mp3', '.ogg', '.opus'}:
        result["errors"].append(f"Unsupported format: {ext}")
        return result
    result["valid"] = True
    result["size_bytes"] = size
    result["format"] = ext
    return result

def normalize_audio(input_path: str, output_path: str, target_sr: int = 16000):
    """Resample audio to target sample rate, mono, and normalize loudness."""
    try:
        import torchaudio
        waveform, sr = torchaudio.load(input_path)
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Resample
        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            waveform = resampler(waveform)
        # Normalize peak
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak * 0.95
        torchaudio.save(output_path, waveform, target_sr)
        return {"ok": True, "duration": waveform.shape[1] / target_sr}
    except ImportError:
        print("WARNING: torchaudio not installed. Skipping normalization.")
        return {"ok": False, "error": "torchaudio not available"}
    except Exception as e:
        return {"ok": False, "error": str(e)}

def build_manifest(data_dir: str, output_path: str):
    """Scan a data directory and build a JSON manifest."""
    manifest = []
    data_path = Path(data_dir)
    for lang_dir in sorted(data_path.iterdir()):
        if not lang_dir.is_dir():
            continue
        lang = lang_dir.name
        for audio_file in sorted(lang_dir.glob("**/*.wav")):
            txt_file = audio_file.with_suffix('.txt')
            transcript = txt_file.read_text(encoding='utf-8').strip() if txt_file.exists() else ""
            meta = AudioMeta(
                audio_path=str(audio_file),
                transcript=transcript,
                language=lang,
                speaker_id=audio_file.parent.name,
                duration_seconds=0.0,  # filled by normalization
                sample_rate=16000,
                recording_quality="medium",
                consent_reference=f"consent_{hashlib.md5(str(audio_file).encode()).hexdigest()[:8]}",
                dataset_source="local",
                split="train",
            )
            manifest.append(asdict(meta))
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Built manifest with {len(manifest)} entries → {output_path}")
    return manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Saraswati Data Preparation")
    parser.add_argument("--data-dir", type=str, default="data/raw", help="Raw data directory")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--manifest", type=str, default="data/manifest.json", help="Output manifest path")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    build_manifest(args.data_dir, args.manifest)
