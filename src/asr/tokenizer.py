import json
from collections import Counter
from pathlib import Path


class KannadaCharTokenizer:
    """
    Character-level tokenizer for Kannada ASR with CTC.
    Includes <pad> and <blank> special tokens.
    """

    PAD = "<pad>"
    BLANK = "<blank>"
    UNK = "<unk>"
    SPACE = " "

    def __init__(self, token_to_id: dict):
        self.token_to_id = token_to_id
        self.id_to_token = {
            token_id: token
            for token, token_id in token_to_id.items()
        }

    @classmethod
    def build(cls, texts: list[str]):
        """Build tokenizer vocabulary from a list of transcripts."""
        counter = Counter()

        for text in texts:
            counter.update(str(text))

        token_to_id = {
            cls.PAD: 0,
            cls.BLANK: 1,
            cls.UNK: 2,
        }

        for char in sorted(counter):
            if char not in token_to_id:
                token_to_id[char] = len(token_to_id)

        return cls(token_to_id)

    def encode(self, text: str) -> list[int]:
        """Convert text to a list of token IDs."""
        return [
            self.token_to_id.get(char, self.token_to_id[self.UNK])
            for char in str(text)
        ]

    def decode(self, ids: list[int]) -> str:
        """Convert token IDs back to text, skipping special tokens."""
        special = {self.PAD, self.BLANK, self.UNK}
        output = []

        for token_id in ids:
            token = self.id_to_token.get(token_id, self.UNK)
            if token not in special:
                output.append(token)

        return "".join(output)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def blank_id(self) -> int:
        return self.token_to_id[self.BLANK]

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.PAD]

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.token_to_id, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path):
        with open(path, "r", encoding="utf-8") as file:
            return cls(json.load(file))
