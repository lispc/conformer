"""Text normalization and sentencepiece tokenizer wrapper."""

import re

import sentencepiece as spm


class TextNormalizer:
    """LibriSpeech-style normalization: uppercase, keep A-Z, space, apostrophe."""

    _disallowed = re.compile(r"[^A-Z' ]+")
    _spaces = re.compile(r"\s+")

    @classmethod
    def normalize(cls, text: str) -> str:
        text = text.upper()
        text = cls._disallowed.sub(" ", text)
        return cls._spaces.sub(" ", text).strip()


class Tokenizer:
    """Thin wrapper around a trained sentencepiece model."""

    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(self, text: str) -> list[int]:
        """Normalize and encode text to token ids."""
        return self.sp.encode(TextNormalizer.normalize(text))

    def decode(self, ids: list[int]) -> str:
        """Decode token ids back to text."""
        return self.sp.decode([int(i) for i in ids])
