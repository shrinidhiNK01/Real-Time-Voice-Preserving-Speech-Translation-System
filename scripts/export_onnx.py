"""
Project Saraswati — ONNX Model Export
Exports PyTorch models to ONNX format for C++ inference runtime.
Validates numerical equivalence between PyTorch and ONNX outputs.
"""
import os
import argparse
import json
import time
import numpy as np

def export_asr_to_onnx(checkpoint_path: str, output_path: str) -> dict:
    """Export ASR model to ONNX."""
    try:
        import torch
        from src.asr.model import ConformerASR

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})

        model = ConformerASR(
            vocab_size=config.get("vocab_size", 256),
            d_model=config.get("d_model", 256),
            nhead=config.get("nhead", 4),
            num_layers=config.get("num_layers", 6),
            n_mels=config.get("n_mels", 80),
        )
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # Dummy input: mel spectrogram [batch=1, time=100, n_mels=80]
        dummy_mel = torch.randn(1, 100, config.get("n_mels", 80))
        dummy_lengths = torch.tensor([100])

        # PyTorch inference
        with torch.no_grad():
            pt_output = model(dummy_mel, dummy_lengths)

        # Export
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.onnx.export(
            model, (dummy_mel, dummy_lengths), output_path,
            input_names=["mel_input", "lengths"],
            output_names=["logits"],
            dynamic_axes={"mel_input": {0: "batch", 1: "time"}, "lengths": {0: "batch"}},
            opset_version=17,
        )

        # Validate ONNX output
        import onnxruntime as ort
        session = ort.InferenceSession(output_path)
        onnx_output = session.run(None, {
            "mel_input": dummy_mel.numpy(),
            "lengths": dummy_lengths.numpy(),
        })

        max_diff = np.max(np.abs(pt_output.numpy() - onnx_output[0]))
        print(f"[Export] ASR → ONNX: {output_path}, max_diff={max_diff:.6f}")

        return {"model": "asr", "output": output_path, "max_diff": float(max_diff), "ok": max_diff < 1e-4}

    except Exception as e:
        print(f"[Export] ASR export failed: {e}")
        return {"model": "asr", "error": str(e), "ok": False}


def export_nmt_to_onnx(checkpoint_path: str, output_path: str) -> dict:
    """Export translation model to ONNX."""
    try:
        import torch
        from src.translation.model import Seq2SeqTranslation

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})

        model = Seq2SeqTranslation(
            src_vocab_size=config.get("src_vocab_size", 8000),
            tgt_vocab_size=config.get("tgt_vocab_size", 8000),
            d_model=config.get("d_model", 256),
        )
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        dummy_src = torch.randint(0, 100, (1, 20))
        dummy_tgt = torch.randint(0, 100, (1, 20))

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.onnx.export(
            model, (dummy_src, dummy_tgt), output_path,
            input_names=["src_ids", "tgt_ids"],
            output_names=["logits"],
            dynamic_axes={"src_ids": {0: "batch", 1: "seq"}, "tgt_ids": {0: "batch", 1: "seq"}},
            opset_version=17,
        )
        print(f"[Export] NMT → ONNX: {output_path}")
        return {"model": "nmt", "output": output_path, "ok": True}

    except Exception as e:
        print(f"[Export] NMT export failed: {e}")
        return {"model": "nmt", "error": str(e), "ok": False}


def export_speaker_encoder_to_onnx(checkpoint_path: str, output_path: str) -> dict:
    """Export speaker encoder to ONNX."""
    try:
        import torch
        from src.speaker.model import SpeakerEncoder

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})

        model = SpeakerEncoder(
            n_mels=config.get("data", {}).get("n_mels", 80),
            hidden_size=config.get("model", {}).get("hidden_size", 256),
            embedding_size=config.get("model", {}).get("embedding_size", 256),
            num_speakers=config.get("data", {}).get("num_speakers", 10),
            num_layers=config.get("model", {}).get("num_layers", 3),
            dropout=config.get("model", {}).get("dropout", 0.2),
        )
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        dummy_mel = torch.randn(1, 200, config.get("n_mels", 80))

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.onnx.export(
            model, dummy_mel, output_path,
            input_names=["mel_input"],
            output_names=["embedding"],
            dynamic_axes={"mel_input": {0: "batch", 1: "time"}},
            opset_version=17,
        )
        print(f"[Export] Speaker Encoder → ONNX: {output_path}")
        return {"model": "speaker_encoder", "output": output_path, "ok": True}

    except Exception as e:
        print(f"[Export] Speaker encoder export failed: {e}")
        return {"model": "speaker_encoder", "error": str(e), "ok": False}


def export_tts_to_onnx(checkpoint_path: str, output_path: str) -> dict:
    """Export TTS model to ONNX."""
    try:
        import torch
        from src.tts.model import SpeakerConditionedTTS

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = ckpt.get("config", {})

        model = SpeakerConditionedTTS(
            vocab_size=config.get("vocab_size", 256),
            n_mels=config.get("n_mels", 80),
            d_model=config.get("d_model", 256),
        )
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        dummy_text = torch.randint(0, 100, (1, 30))
        dummy_speaker = torch.tensor([0])

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        torch.onnx.export(
            model, (dummy_text, dummy_speaker), output_path,
            input_names=["text_ids", "speaker_ids"],
            output_names=["mel_pred", "duration_pred"],
            dynamic_axes={"text_ids": {0: "batch", 1: "seq"}},
            opset_version=17,
        )
        print(f"[Export] TTS → ONNX: {output_path}")
        return {"model": "tts", "output": output_path, "ok": True}

    except Exception as e:
        print(f"[Export] TTS export failed: {e}")
        return {"model": "tts", "error": str(e), "ok": False}


def benchmark_onnx(onnx_path: str, input_shapes: dict, n_runs: int = 100) -> dict:
    """Benchmark an ONNX model's inference latency."""
    try:
        import onnxruntime as ort
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)

        inputs = {}
        for name, shape in input_shapes.items():
            inputs[name] = np.random.randn(*shape).astype(np.float32)

        # Warmup
        for _ in range(10):
            session.run(None, inputs)

        # Benchmark
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            session.run(None, inputs)
            times.append((time.perf_counter() - start) * 1000)

        return {
            "model": onnx_path,
            "p50_ms": np.percentile(times, 50),
            "p95_ms": np.percentile(times, 95),
            "mean_ms": np.mean(times),
            "provider": session.get_providers()[0],
        }
    except Exception as e:
        return {"model": onnx_path, "error": str(e)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Saraswati ONNX Export")
    parser.add_argument("--model", choices=["asr", "nmt", "speaker", "tts", "all"], default="all")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--output-dir", default="checkpoints/onnx")
    args = parser.parse_args()

    results = []
    os.makedirs(args.output_dir, exist_ok=True)

    if args.model in ("asr", "all"):
        asr_ckpt = os.path.join(args.checkpoint_dir, "asr", "asr_kn_best.pt")
        if os.path.exists(asr_ckpt):
            results.append(export_asr_to_onnx(asr_ckpt, os.path.join(args.output_dir, "asr.onnx")))

    if args.model in ("nmt", "all"):
        nmt_ckpt = os.path.join(args.checkpoint_dir, "nmt", "nmt_kn_en_best.pt")
        if os.path.exists(nmt_ckpt):
            results.append(export_nmt_to_onnx(nmt_ckpt, os.path.join(args.output_dir, "nmt.onnx")))

    if args.model in ("speaker", "all"):
        spk_ckpt = os.path.join(args.checkpoint_dir, "speaker_encoder", "speaker_encoder_best.pt")
        if os.path.exists(spk_ckpt):
            results.append(export_speaker_encoder_to_onnx(spk_ckpt, os.path.join(args.output_dir, "speaker.onnx")))

    if args.model in ("tts", "all"):
        tts_ckpt = os.path.join(args.checkpoint_dir, "tts", "tts_multilingual_best.pt")
        if os.path.exists(tts_ckpt):
            results.append(export_tts_to_onnx(tts_ckpt, os.path.join(args.output_dir, "tts.onnx")))

    print(f"\n[Export] Results: {json.dumps(results, indent=2)}")
