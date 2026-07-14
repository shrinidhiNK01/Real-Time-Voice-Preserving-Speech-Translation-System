import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for TTS Transformer."""

    def __init__(self, d_model, max_length=2048):
        super().__init__()

        positions = torch.arange(max_length).unsqueeze(1)
        divisions = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        encoding = torch.zeros(max_length, d_model)
        encoding[:, 0::2] = torch.sin(positions * divisions)
        encoding[:, 1::2] = torch.cos(positions * divisions)

        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, x):
        return x + self.encoding[:, :x.size(1)]


class DurationPredictor(nn.Module):
    """
    Predicts duration (number of mel frames) for each input token.
    Used in non-autoregressive TTS to expand text to mel length.
    """

    def __init__(self, d_model, kernel_size=3, dropout=0.1):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        self.projection = nn.Linear(d_model, 1)

    def forward(self, x):
        # x: [batch, seq_len, d_model]
        out = x.transpose(1, 2)  # [batch, d_model, seq_len]
        out = self.layers[0](out)
        out = self.layers[1](out)
        out = out.transpose(1, 2)
        out = self.layers[2](out)
        out = self.layers[3](out)
        out = out.transpose(1, 2)
        out = self.layers[4](out)
        out = self.layers[5](out)
        out = out.transpose(1, 2)
        out = self.layers[6](out)
        out = self.layers[7](out)
        duration = self.projection(out).squeeze(-1)
        return torch.relu(duration)


class LengthRegulator(nn.Module):
    """Expands encoder output according to predicted or target durations."""

    def forward(self, encoder_output, durations):
        """
        encoder_output: [batch, text_len, d_model]
        durations: [batch, text_len] (integer frame counts)
        Returns: [batch, mel_len, d_model]
        """
        outputs = []
        for i in range(encoder_output.size(0)):
            expanded = torch.repeat_interleave(
                encoder_output[i],
                durations[i].long(),
                dim=0,
            )
            outputs.append(expanded)

        # Pad to same length
        max_len = max(o.size(0) for o in outputs)
        d_model = encoder_output.size(2)

        padded = torch.zeros(
            len(outputs), max_len, d_model,
            device=encoder_output.device,
        )

        for i, output in enumerate(outputs):
            padded[i, :output.size(0)] = output

        return padded


class SpeakerConditionedTTS(nn.Module):
    """
    Non-autoregressive TTS model conditioned on speaker embeddings.
    Text + Speaker Embedding -> Mel Spectrogram

    Architecture:
    - Text embedding + positional encoding + speaker embedding
    - Transformer encoder
    - Duration predictor + length regulator
    - Transformer decoder
    - Linear projection to mel bins
    """

    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 80,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        num_speakers: int = 1,
        speaker_embedding_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model

        self.text_embedding = nn.Embedding(vocab_size, d_model)
        self.speaker_embedding = nn.Embedding(num_speakers, speaker_embedding_size)
        self.speaker_projection = nn.Linear(speaker_embedding_size, d_model)
        self.position = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
        )

        self.duration_predictor = DurationPredictor(d_model, dropout=dropout)
        self.length_regulator = LengthRegulator()

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=num_decoder_layers,
        )

        self.mel_projection = nn.Linear(d_model, n_mels)

    def forward(self, text_ids, speaker_ids=None, durations=None, speaker_embedding=None):
        """
        text_ids:    [batch, text_len]
        speaker_ids: [batch]
        durations:   [batch, text_len] (optional, for training)

        Returns:
            mel_pred:     [batch, mel_len, n_mels]
            duration_pred: [batch, text_len]
        """
        # Text + speaker conditioning
        text_emb = self.text_embedding(text_ids) * math.sqrt(self.d_model)
        text_emb = self.position(text_emb)

        if speaker_embedding is not None:
            # Zero-shot voice cloning case: embedding comes from SpeakerEncoder
            speaker_emb = self.speaker_projection(speaker_embedding)
        else:
            # Multi-speaker case: embedding comes from internal lookup
            speaker_emb = self.speaker_embedding(speaker_ids)
            speaker_emb = self.speaker_projection(speaker_emb)
        # Broadcast speaker embedding across text sequence
        text_emb = text_emb + speaker_emb.unsqueeze(1)

        # Encode
        encoded = self.encoder(text_emb)

        # Predict durations
        duration_pred = self.duration_predictor(encoded)

        # Expand using durations
        if durations is not None:
            regulated = self.length_regulator(encoded, durations)
        else:
            # During inference, use predicted durations
            regulated = self.length_regulator(
                encoded, duration_pred.round().clamp(min=1)
            )

        # Decode
        decoded = self.decoder(regulated)

        # Project to mel
        mel_pred = self.mel_projection(decoded)

        return mel_pred, duration_pred
