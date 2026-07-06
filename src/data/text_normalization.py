import re
import unicodedata


def normalize_kannada_text(text: str) -> str:
    """
    Conservative text cleanup for Kannada transcripts.
    Do not aggressively remove Kannada characters.
    """
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.strip()

    # Replace repeated whitespace with one space
    text = re.sub(r"\s+", " ", text)

    # Remove zero-width characters that can break tokenization
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    return text
