"""Compare speaker similarity between two audio files."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.speaker_service import SpeakerService


CHECKPOINT_PATH = "checkpoints/speaker_encoder/best_model.pt"


def main():
    audio_a = input("Path to audio file A: ").strip()
    audio_b = input("Path to audio file B: ").strip()

    if not Path(audio_a).exists():
        raise FileNotFoundError(f"File not found: {audio_a}")
    if not Path(audio_b).exists():
        raise FileNotFoundError(f"File not found: {audio_b}")

    service = SpeakerService(CHECKPOINT_PATH)

    embedding_a = service.extract_embedding(audio_a)
    embedding_b = service.extract_embedding(audio_b)

    similarity = F.cosine_similarity(
        embedding_a.flatten().unsqueeze(0),
        embedding_b.flatten().unsqueeze(0),
    ).item()

    print(f"\nSpeaker similarity: {similarity:.4f}")
    print("(1.0 = identical, 0.0 = completely different)")

    if similarity > 0.8:
        print("Result: Likely the same speaker")
    elif similarity > 0.5:
        print("Result: Possibly the same speaker")
    else:
        print("Result: Likely different speakers")


if __name__ == "__main__":
    main()
