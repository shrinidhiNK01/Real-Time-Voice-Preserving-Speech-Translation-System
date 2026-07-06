import torch

from src.translation.decode import greedy_decode
from src.translation.model import TranslationTransformer
from src.translation.tokenizer import CharTokenizer


class TranslationService:
    """Wraps the trained translation model for pipeline use."""

    def __init__(
        self,
        checkpoint_path,
        source_tokenizer_path,
        target_tokenizer_path,
    ):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.source_tokenizer = CharTokenizer.load(source_tokenizer_path)
        self.target_tokenizer = CharTokenizer.load(target_tokenizer_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model = TranslationTransformer(
            source_vocab_size=self.source_tokenizer.vocab_size,
            target_vocab_size=self.target_tokenizer.vocab_size,
            **checkpoint["config"]["model"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def translate(self, text: str) -> str:
        """Translate source text to target language."""
        source_ids = self.source_tokenizer.encode(
            text, add_bos=True, add_eos=True,
        )

        source_tensor = torch.tensor(
            [source_ids], dtype=torch.long, device=self.device,
        )

        output_ids = greedy_decode(
            model=self.model,
            source_ids=source_tensor,
            source_pad_id=self.source_tokenizer.pad_id,
            target_tokenizer=self.target_tokenizer,
        )[0]

        return self.target_tokenizer.decode(output_ids).strip()
