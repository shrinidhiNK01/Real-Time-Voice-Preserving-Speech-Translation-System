"""Tests for translation tokenizer and model."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.translation.tokenizer import CharTokenizer
from src.translation.model import TranslationTransformer


def test_char_tokenizer_build():
    texts = ["hello world", "testing 123"]
    tokenizer = CharTokenizer.build(texts)

    assert tokenizer.vocab_size >= 4  # pad, bos, eos, unk + chars


def test_char_tokenizer_encode_decode():
    texts = ["hello"]
    tokenizer = CharTokenizer.build(texts)

    encoded = tokenizer.encode("hello", add_bos=True, add_eos=True)
    decoded = tokenizer.decode(encoded)

    assert decoded == "hello"
    assert encoded[0] == tokenizer.bos_id
    assert encoded[-1] == tokenizer.eos_id


def test_translation_model_forward():
    model = TranslationTransformer(
        source_vocab_size=50, target_vocab_size=60,
        d_model=64, nhead=4,
        num_encoder_layers=2, num_decoder_layers=2,
        dim_feedforward=128, dropout=0.1,
    )

    source_ids = torch.randint(0, 50, (2, 10))
    target_ids = torch.randint(0, 60, (2, 8))

    logits = model(source_ids=source_ids, target_input_ids=target_ids)

    assert logits.shape == (2, 8, 60)
