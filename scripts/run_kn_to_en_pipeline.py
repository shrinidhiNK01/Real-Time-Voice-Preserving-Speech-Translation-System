"""Run the end-to-end Kannada->English pipeline on an input audio file."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.asr_service import ASRService
from src.pipeline.translation_service import TranslationService
from src.pipeline.speaker_service import SpeakerService
from src.pipeline.orchestrator import PipelineOrchestrator


# Checkpoint paths — update these after training your models
ASR_CHECKPOINT = "checkpoints/asr_kannada_baseline/best_model.pt"
ASR_TOKENIZER = "configs/kannada_char_tokenizer.json"

TRANSLATION_CHECKPOINT = "checkpoints/translation_kn_en/best_model.pt"
SOURCE_TOKENIZER = "configs/kannada_translation_tokenizer.json"
TARGET_TOKENIZER = "configs/english_translation_tokenizer.json"

SPEAKER_CHECKPOINT = "checkpoints/speaker_encoder/best_model.pt"

INPUT_AUDIO = "data/samples/input.wav"


def main():
    print("=" * 60)
    print("Project Saraswati — Speech Translation Pipeline")
    print("=" * 60)

    # Load services (only load what's available)
    asr_service = None
    translation_service = None
    speaker_service = None

    if Path(ASR_CHECKPOINT).exists() and Path(ASR_TOKENIZER).exists():
        print("\n[Loading] ASR model...")
        asr_service = ASRService(ASR_CHECKPOINT, ASR_TOKENIZER)
        print("[Ready] ASR model loaded.")
    else:
        print("[Skip] ASR model not trained yet.")

    if (Path(TRANSLATION_CHECKPOINT).exists() and
            Path(SOURCE_TOKENIZER).exists() and
            Path(TARGET_TOKENIZER).exists()):
        print("[Loading] Translation model...")
        translation_service = TranslationService(
            TRANSLATION_CHECKPOINT, SOURCE_TOKENIZER, TARGET_TOKENIZER,
        )
        print("[Ready] Translation model loaded.")
    else:
        print("[Skip] Translation model not trained yet.")

    if Path(SPEAKER_CHECKPOINT).exists():
        print("[Loading] Speaker encoder...")
        speaker_service = SpeakerService(SPEAKER_CHECKPOINT)
        print("[Ready] Speaker encoder loaded.")
    else:
        print("[Skip] Speaker encoder not trained yet.")

    # Run pipeline
    pipeline = PipelineOrchestrator(
        asr_service=asr_service,
        translation_service=translation_service,
        speaker_service=speaker_service,
    )

    audio_path = sys.argv[1] if len(sys.argv) > 1 else INPUT_AUDIO

    if not Path(audio_path).exists():
        print(f"\nError: Audio file not found: {audio_path}")
        print("Place a .wav file at data/samples/input.wav or pass a path as argument.")
        return

    print(f"\n[Input] {audio_path}")
    print("-" * 60)

    result = pipeline.run(
        input_audio_path=audio_path,
        source_language="kannada",
        target_language="english",
    )

    print("\n" + "=" * 60)
    print("Pipeline Result")
    print("=" * 60)
    print(f"Status:      {result['status']}")
    print(f"ASR:         {result['asr_transcript']}")
    print(f"Translation: {result['translated_text']}")
    print(f"Speaker:     {result['speaker_embedding_path']}")
    print(f"Audio out:   {result['output_audio_path']}")

    if result["errors"]:
        print(f"\nErrors: {result['errors']}")


if __name__ == "__main__":
    main()
