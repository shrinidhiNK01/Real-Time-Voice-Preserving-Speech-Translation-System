import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for Transformer models."""

    def __init__(self, d_model, max_length=512):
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


class TranslationTransformer(nn.Module):
    """
    Encoder-decoder Transformer for text-to-text translation.
    Trained from randomly initialized weights.
    """

    def __init__(
        self,
        source_vocab_size,
        target_vocab_size,
        d_model=256,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()

        self.d_model = d_model

        self.source_embedding = nn.Embedding(source_vocab_size, d_model)
        self.target_embedding = nn.Embedding(target_vocab_size, d_model)
        self.position = PositionalEncoding(d_model)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.output_layer = nn.Linear(d_model, target_vocab_size)

    def forward(
        self,
        source_ids,
        target_input_ids,
        source_padding_mask=None,
        target_padding_mask=None,
        target_causal_mask=None,
    ):
        source = self.source_embedding(source_ids) * math.sqrt(self.d_model)
        target = self.target_embedding(target_input_ids) * math.sqrt(self.d_model)

        source = self.position(source)
        target = self.position(target)

        output = self.transformer(
            src=source,
            tgt=target,
            tgt_mask=target_causal_mask,
            src_key_padding_mask=source_padding_mask,
            tgt_key_padding_mask=target_padding_mask,
            memory_key_padding_mask=source_padding_mask,
        )

        return self.output_layer(output)
