import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeakerEncoder(nn.Module):
    """
    Speaker encoder: extracts a fixed-size speaker embedding from mel spectrograms.
    Uses BiLSTM + mean pooling + linear projection.
    The embedding is L2-normalized for cosine similarity comparisons.
    """

    def __init__(
        self,
        n_mels: int,
        hidden_size: int,
        embedding_size: int,
        num_speakers: int,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.encoder = nn.LSTM(
            input_size=n_mels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.embedding_layer = nn.Linear(
            hidden_size * 2,
            embedding_size,
        )

        self.classifier = nn.Linear(
            embedding_size,
            num_speakers,
        )

    def forward(self, mels, lengths=None):
        """
        Input:  mels [batch, time, n_mels]
        Output: (embedding [batch, embedding_size], logits [batch, num_speakers])
        """
        encoded, _ = self.encoder(mels)

        # Mean pooling across time, respecting actual lengths
        if lengths is None:
            pooled = encoded.mean(dim=1)
        else:
            mask = torch.arange(
                encoded.size(1),
                device=encoded.device,
            ).unsqueeze(0) < lengths.unsqueeze(1)

            mask = mask.unsqueeze(-1).float()

            pooled = (encoded * mask).sum(dim=1)
            pooled = pooled / mask.sum(dim=1).clamp(min=1.0)

        embedding = self.embedding_layer(pooled)
        embedding = F.normalize(embedding, p=2, dim=1)

        logits = self.classifier(embedding)

        return embedding, logits
