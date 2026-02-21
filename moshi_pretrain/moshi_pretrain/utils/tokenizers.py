"""Text tokenizer wrappers."""

from __future__ import annotations

from typing import List, Optional


def get_tokenizer(tokenizer_path: str):
    """
    Load a SentencePiece tokenizer.

    Args:
        tokenizer_path: path to the .spm / .model file.
    Returns:
        A SentencePieceProcessor instance.
    """
    try:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor()
        sp.load(tokenizer_path)
        return sp
    except ImportError:
        raise RuntimeError(
            "sentencepiece is required for text tokenization. "
            "Install with: pip install sentencepiece"
        )


def encode_text(
    text: str,
    tokenizer,
    bos: bool = True,
    eos: bool = True,
    bos_id: int = 1,
    eos_id: int = 2,
) -> List[int]:
    """Encode text to token ids."""
    ids = tokenizer.encode(text)
    if bos:
        ids = [bos_id] + ids
    if eos:
        ids = ids + [eos_id]
    return ids


def decode_text(ids: List[int], tokenizer) -> str:
    """Decode token ids to text."""
    # Filter special tokens
    ids = [i for i in ids if i > 2]
    return tokenizer.decode(ids)
