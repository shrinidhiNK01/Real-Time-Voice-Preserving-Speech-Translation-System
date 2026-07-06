import json
import uuid
from pathlib import Path
from datetime import datetime

import torch


class PipelineOrchestrator:
    """
    End-to-end speech translation pipeline.

    Flow:
    Input audio -> ASR -> source text -> Translation -> target text
                   └-> Speaker encoder -> speaker embedding
    
    Future: target text + speaker embedding -> TTS -> translated speech
    """

    def __init__(
        self,
        asr_service=None,
        translation_service=None,
        speaker_service=None,
    ):
        self.asr = asr_service
        self.translation = translation_service
        self.speaker = speaker_service

    def run(
        self,
        input_audio_path: str,
        source_language: str = "kannada",
        target_language: str = "english",
        output_dir: str = "outputs/pipeline",
    ) -> dict:
        """
        Run the full pipeline on an input audio file.
        Returns a result dict with all intermediate outputs.
        """
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        result = {
            "run_id": run_id,
            "input_audio_path": input_audio_path,
            "source_language": source_language,
            "target_language": target_language,
            "asr_transcript": None,
            "translated_text": None,
            "speaker_embedding_path": None,
            "output_audio_path": None,
            "status": "started",
            "errors": [],
        }

        # Step 1: ASR — speech to text
        if self.asr is not None:
            try:
                transcript = self.asr.transcribe(input_audio_path)
                result["asr_transcript"] = transcript
                result["status"] = "asr_complete"
                print(f"[ASR] {transcript}")
            except Exception as e:
                result["errors"].append(f"ASR error: {e}")
                result["status"] = "asr_failed"
        else:
            result["errors"].append("ASR service not loaded")

        # Step 2: Translation — source text to target text
        if self.translation is not None and result["asr_transcript"]:
            try:
                translated = self.translation.translate(result["asr_transcript"])
                result["translated_text"] = translated
                result["status"] = "translation_complete"
                print(f"[Translation] {translated}")
            except Exception as e:
                result["errors"].append(f"Translation error: {e}")
                result["status"] = "translation_failed"

        # Step 3: Speaker embedding extraction
        if self.speaker is not None:
            try:
                embedding = self.speaker.extract_embedding(input_audio_path)
                embedding_path = str(output_path / f"{run_id}_speaker_embedding.pt")
                torch.save(embedding, embedding_path)
                result["speaker_embedding_path"] = embedding_path
                print(f"[Speaker] Embedding saved: {embedding_path}")
            except Exception as e:
                result["errors"].append(f"Speaker encoder error: {e}")

        # Step 4: TTS — target text + speaker embedding -> speech
        # (Will be connected when TTS model is trained)
        if result["translated_text"] and result["speaker_embedding_path"]:
            result["status"] = "text_translation_complete"
            # Future: result["output_audio_path"] = tts_output_path

        # Save result JSON
        result_path = output_path / f"{run_id}_result.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"\n[Pipeline] Result saved: {result_path}")

        return result
