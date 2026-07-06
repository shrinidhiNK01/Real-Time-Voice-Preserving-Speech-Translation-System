"""Tests for ASR tokenizer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asr.tokenizer import KannadaCharTokenizer


def test_build_tokenizer():
    texts = ["ನಮಸ್ಕಾರ", "ಹೇಗಿದ್ದೀರಿ"]
    tokenizer = KannadaCharTokenizer.build(texts)
    assert tokenizer.vocab_size >= 5  # pad, blank, unk + characters


def test_encode_decode():
    texts = ["ನಮಸ್ಕಾರ", "ಹಲೋ"]
    tokenizer = KannadaCharTokenizer.build(texts)

    encoded = tokenizer.encode("ನಮಸ್ಕಾರ")
    decoded = tokenizer.decode(encoded)

    assert decoded == "ನಮಸ್ಕಾರ"
    assert len(encoded) == len("ನಮಸ್ಕಾರ")


def test_blank_and_pad():
    texts = ["ಟೆಸ್ಟ"]
    tokenizer = KannadaCharTokenizer.build(texts)

    assert tokenizer.blank_id == 1
    assert tokenizer.pad_id == 0


def test_unknown_character():
    texts = ["abc"]
    tokenizer = KannadaCharTokenizer.build(texts)

    encoded = tokenizer.encode("xyz")
    # x, y, z are not in vocabulary, should map to UNK
    assert all(tid == tokenizer.token_to_id["<unk>"] for tid in encoded)
