import torch
import torch.nn as nn


class KannadaCTCASR(nn.Module):
    """
    CTC-based ASR model: Conv1D feature extractor + BiLSTM encoder + linear classifier.
    Input: mel spectrograms [batch, time, n_mels]
    Output: logits [batch, time, vocab_size]
    """

    def __init__(
        self,
        n_mels: int,
        vocab_size: int,
        hidden_size: int = 256,
        num_lstm_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(n_mels, hidden_size, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.encoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )

        self.classifier = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        """
        Input:  [batch, time, n_mels]
        Output: [batch, time, vocab_size]
        """
        x = mels.transpose(1, 2)          # [batch, n_mels, time]
        x = self.feature_extractor(x)
        x = x.transpose(1, 2)             # [batch, time, hidden]

        x, _ = self.encoder(x)
        logits = self.classifier(x)

        return logits
