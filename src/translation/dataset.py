import pandas as pd
import torch
from torch.utils.data import Dataset


class TranslationDataset(Dataset):
    """Dataset for parallel text translation (source → target)."""

    def __init__(self, csv_path, source_tokenizer, target_tokenizer):
        self.df = pd.read_csv(csv_path)
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        source_text = str(row["source_text"])
        target_text = str(row["target_text"])

        source_ids = self.source_tokenizer.encode(
            source_text,
            add_bos=True,
            add_eos=True,
        )

        target_ids = self.target_tokenizer.encode(
            target_text,
            add_bos=True,
            add_eos=True,
        )

        return {
            "source_ids": torch.tensor(source_ids, dtype=torch.long),
            "target_ids": torch.tensor(target_ids, dtype=torch.long),
            "source_text": source_text,
            "target_text": target_text,
        }
