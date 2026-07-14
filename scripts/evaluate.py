"""
Project Saraswati — Evaluation Script
Computes WER, BLEU, speaker similarity, and latency metrics.
"""
import os, json, argparse
from dataclasses import dataclass

@dataclass
class EvalResult:
    metric: str
    language: str
    value: float
    details: str

def evaluate_asr(predictions, references, language):
    """Word Error Rate (WER) and Character Error Rate (CER)."""
    results = []
    try:
        import jiwer
        wer = jiwer.wer(references, predictions)
        cer = jiwer.cer(references, predictions)
        results.append(EvalResult("WER", language, wer, f"{wer*100:.1f}%"))
        results.append(EvalResult("CER", language, cer, f"{cer*100:.1f}%"))
    except ImportError:
        print("[Eval] jiwer not installed. pip install jiwer")
        results.append(EvalResult("WER", language, -1, "jiwer not available"))
    return results

def evaluate_translation(predictions, references, src_lang, tgt_lang):
    """BLEU and chrF scores."""
    results = []
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu(predictions, [references])
        chrf = sacrebleu.corpus_chrf(predictions, [references])
        pair = f"{src_lang}→{tgt_lang}"
        results.append(EvalResult("BLEU", pair, bleu.score, f"{bleu.score:.1f}"))
        results.append(EvalResult("chrF", pair, chrf.score, f"{chrf.score:.1f}"))
    except ImportError:
        print("[Eval] sacrebleu not installed. pip install sacrebleu")
    return results

def evaluate_speaker_similarity(ref_embedding, gen_embedding):
    """Cosine similarity between speaker embeddings."""
    try:
        import numpy as np
        ref = np.array(ref_embedding)
        gen = np.array(gen_embedding)
        sim = np.dot(ref, gen) / (np.linalg.norm(ref) * np.linalg.norm(gen))
        return EvalResult("Speaker Cosine Sim", "all", float(sim), f"{sim:.4f}")
    except Exception as e:
        return EvalResult("Speaker Cosine Sim", "all", -1, str(e))

def generate_report(results, output_path):
    """Generate evaluation report."""
    report = {"results": []}
    for r in results:
        report["results"].append({
            "metric": r.metric, "language": r.language,
            "value": r.value, "details": r.details
        })
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"[Eval] Report saved: {output_path}")
    for r in results:
        print(f"  {r.metric} [{r.language}]: {r.details}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="reports/evaluation.json")
    args = p.parse_args()
    # Demo with mock data
    results = []
    results.extend(evaluate_asr(["hello world"], ["hello world"], "en"))
    results.extend(evaluate_translation(["hello world"], ["hello world"], "kn", "en"))
    generate_report(results, args.output)
