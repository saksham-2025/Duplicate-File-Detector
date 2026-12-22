"""Standalone sliding-window text chunking module for DupDetect AI."""

from __future__ import annotations


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[str]:
    """Split text into ordered, overlapping character-length chunks.

    Args:
        text: Input string to split into chunks.
        chunk_size: Maximum character length of each chunk (must be an int > 0).
        overlap: Number of overlapping characters between consecutive chunks
            (must be an int with 0 <= overlap < chunk_size).

    Returns:
        A list of text chunks preserving original content and order.
        Returns an empty list if text is empty ("").

    Raises:
        TypeError: If text is not a str, or if chunk_size/overlap is not an int
            (booleans are rejected).
        ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}.")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError(
            f"chunk_size must be an int, got {type(chunk_size).__name__}."
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError(f"overlap must be an int, got {type(overlap).__name__}.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size ({chunk_size}), "
            f"got {overlap}."
        )

    if text == "":
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= text_length:
            break
        start += step

    return chunks
