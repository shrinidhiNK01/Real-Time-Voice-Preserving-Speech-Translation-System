import json
from collections import Counter
from pathlib import Path


class CharTokenizer:
    """
    Character-level tokenizer for translation with BOS/EOS tokens.
    Used for both source (Kannada) and target (English) languages.
    """

    PAD = "<pad>"
    BOS = "<bos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, token_to_id):
        self.token_to_id = token_to_id
        self.id_to_token = {
            token_id: token
            for token, token_id in token_to_id.items()
        }

    @classmethod
    def build(cls, texts):
        """Build vocabulary from a list of text strings."""
        counter = Counter()

        for text in texts:
            counter.update(str(text))

        token_to_id = {
            cls.PAD: 0,
            cls.BOS: 1,
            cls.EOS: 2,
            cls.UNK: 3,
        }

        for char in sorted(counter):
            if char not in token_to_id:
                token_to_id[char] = len(token_to_id)

        return cls(token_to_id)

    def encode(self, text, add_bos=False, add_eos=False):
        """Convert text to token IDs, optionally adding BOS/EOS."""
        ids = []

        if add_bos:
            ids.append(self.token_to_id[self.BOS])

        ids.extend(
            self.token_to_id.get(char, self.token_to_id[self.UNK])
            for char in str(text)
        )

        if add_eos:
            ids.append(self.token_to_id[self.EOS])

        return ids

    def decode(self, ids, skip_special_tokens=True):
        """Convert token IDs back to text."""
        special = {self.PAD, self.BOS, self.EOS}

        output = []
        for token_id in ids:
            token = self.id_to_token.get(token_id, self.UNK)

            if skip_special_tokens and token in special:
                continue

            output.append(token)

        return "".join(output)

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    @property
    def pad_id(self):
        return self.token_to_id[self.PAD]

    @property
    def bos_id(self):
        return self.token_to_id[self.BOS]

    @property
    def eos_id(self):
        return self.token_to_id[self.EOS]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            json.dump(self.token_to_id, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            return cls(json.load(file))
