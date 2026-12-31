"""Text normalization utilities used by training and inference."""
import re
import unicodedata

def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without deleting meaningful words."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u200b", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()
