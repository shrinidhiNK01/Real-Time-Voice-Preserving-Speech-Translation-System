"""
Project Saraswati — Simple Vocoder
Converts mel spectrograms to waveforms. Uses transposed convolutions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleVocoder(nn.Module):
    """
    Lightweight neural vocoder using transposed convolutions.
    Mel spectrogram → Waveform.
    For production, replace with HiFi-GAN or similar.
    """

    def __init__(self, n_mels: int = 80, upsample_rates=(8, 8, 4)):
        super().__init__()
        self.n_mels = n_mels

        channels = 256
        self.pre_conv = nn.Conv1d(n_mels, channels, kernel_size=7, padding=3)

        self.upsamples = nn.ModuleList()
        self.res_blocks = nn.ModuleList()

        for i, rate in enumerate(upsample_rates):
            in_ch = channels // (2 ** i) if i > 0 else channels
            out_ch = channels // (2 ** (i + 1))
            self.upsamples.append(
                nn.ConvTranspose1d(
                    in_ch, out_ch,
                    kernel_size=rate * 2,
                    stride=rate,
                    padding=rate // 2,
                )
            )
            self.res_blocks.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
                )
            )

        final_ch = channels // (2 ** len(upsample_rates))
        self.post_conv = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(final_ch, 1, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        mel: [batch, mel_len, n_mels] or [batch, n_mels, mel_len]
        Returns: [batch, waveform_len]
        """
        if mel.dim() == 2:
            mel = mel.unsqueeze(0)

        # Ensure shape is [batch, n_mels, mel_len]
        if mel.shape[1] != self.n_mels and mel.shape[2] == self.n_mels:
            mel = mel.transpose(1, 2)

        x = self.pre_conv(mel)

        for up, res in zip(self.upsamples, self.res_blocks):
            x = F.leaky_relu(x, 0.1)
            x = up(x)
            x = x + res(x)

        x = self.post_conv(x)
        return x.squeeze(1)  # [batch, waveform_len]
