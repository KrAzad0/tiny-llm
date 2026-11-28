"""Fixed-vocabulary UTF-8 byte tokenizer."""

from collections.abc import Iterable

VOCAB_SIZE = 256


def encode(text: str) -> list[int]:
    """Map each UTF-8 byte to its integer value."""
    return list(text.encode("utf-8"))


def decode(tokens: Iterable[int]) -> str:
    """Decode byte IDs, replacing malformed or incomplete UTF-8."""
    return bytes(tokens).decode("utf-8", errors="replace")
