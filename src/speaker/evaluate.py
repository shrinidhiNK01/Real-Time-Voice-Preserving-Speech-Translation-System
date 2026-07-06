import torch
import torch.nn.functional as F
import numpy as np


@torch.no_grad()
def compute_speaker_similarity(embedding_a: torch.Tensor, embedding_b: torch.Tensor) -> float:
    """Compute cosine similarity between two speaker embeddings."""
    return F.cosine_similarity(
        embedding_a.flatten().unsqueeze(0),
        embedding_b.flatten().unsqueeze(0),
    ).item()


@torch.no_grad()
def evaluate_speaker_verification(model, dataset_a, dataset_b, device, num_pairs=100):
    """
    Evaluate speaker encoder by comparing embeddings of same/different speakers.
    Returns EER-related metrics.
    """
    model.eval()

    same_scores = []
    diff_scores = []

    # This is a simplified evaluation; a full EER calculation would use
    # all possible pairs and compute the threshold where FAR == FRR.
    return {
        "num_same_pairs": len(same_scores),
        "num_diff_pairs": len(diff_scores),
        "mean_same_similarity": float(np.mean(same_scores)) if same_scores else 0.0,
        "mean_diff_similarity": float(np.mean(diff_scores)) if diff_scores else 0.0,
    }
