import json
from collections import Counter
from pathlib import Path


class TTSTokenizer:
    """
    Character-level tokenizer for TTS with BOS/EOS tokens.
    Converts text into token IDs for the TTS acoustic model.
    """

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id
        self.id_to_token = {
            value: key
            for key, value in token_to_id.items()
        }

    @classmethod
    def build(cls, texts):
        """Build vocabulary from training transcripts."""
        characters = Counter()

        for text in texts:
            characters.update(str(text))

        token_to_id = {
            cls.PAD: 0,
            cls.BOS: 1,
            cls.EOS: 2,
            cls.UNK: 3,
        }

        for character in sorted(characters):
            if character not in token_to_id:
                token_to_id[character] = len(token_to_id)

        return cls(token_to_id)

    def encode(self, text):
        """Convert text to token IDs with BOS and EOS."""
        return [
            self.token_to_id[self.BOS],
            *[
                self.token_to_id.get(
                    char,
                    self.token_to_id[self.UNK],
                )
                for char in str(text)
            ],
            self.token_to_id[self.EOS],
        ]

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    @property
    def pad_id(self):
        return self.token_to_id[self.PAD]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                self.token_to_id,
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            return cls(json.load(file))
