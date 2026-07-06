import torch
import torch.nn as nn


class TTSLoss(nn.Module):
    """
    Combined loss for TTS training:
    - Mel reconstruction loss (L1)
    - Duration prediction loss (MSE)
    """

    def __init__(self, mel_weight=1.0, duration_weight=0.1):
        super().__init__()
        self.mel_loss = nn.L1Loss()
        self.duration_loss = nn.MSELoss()
        self.mel_weight = mel_weight
        self.duration_weight = duration_weight

    def forward(self, mel_pred, mel_target, duration_pred, duration_target, mel_lengths):
        """
        mel_pred:        [batch, mel_len, n_mels]
        mel_target:      [batch, mel_len, n_mels]
        duration_pred:   [batch, text_len]
        duration_target: [batch, text_len]
        mel_lengths:     [batch]
        """
        # Mask mel loss to actual lengths
        max_len = min(mel_pred.size(1), mel_target.size(1))
        mel_pred_trimmed = mel_pred[:, :max_len, :]
        mel_target_trimmed = mel_target[:, :max_len, :]

        mel_l = self.mel_loss(mel_pred_trimmed, mel_target_trimmed)
        dur_l = self.duration_loss(duration_pred, duration_target.float())

        total = self.mel_weight * mel_l + self.duration_weight * dur_l

        return {
            "total": total,
            "mel_loss": mel_l.item(),
            "duration_loss": dur_l.item(),
        }
