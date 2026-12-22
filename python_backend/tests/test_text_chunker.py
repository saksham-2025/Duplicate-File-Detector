"""Focused unit tests for app.text_chunker."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.text_chunker import chunk_text  # noqa: E402


class TestTextChunker(unittest.TestCase):
    def test_empty_text_returns_empty_list(self) -> None:
        self.assertEqual(chunk_text(""), [])

    def test_text_shorter_than_chunk_size(self) -> None:
        text = "Short document content."
        self.assertEqual(chunk_text(text, chunk_size=100, overlap=20), [text])

    def test_text_equal_to_chunk_size(self) -> None:
        text = "A" * 10
        self.assertEqual(chunk_text(text, chunk_size=10, overlap=3), [text])

    def test_text_longer_than_chunk_size_and_no_redundant_tail(self) -> None:
        text = "ABCDEFGHIJ"
        chunks = chunk_text(text, chunk_size=4, overlap=1)
        self.assertEqual(chunks, ["ABCD", "DEFG", "GHIJ"])

        # Exact landing on end with overlap=2 must not emit a duplicate tail chunk.
        self.assertEqual(chunk_text("ABCDEF", chunk_size=4, overlap=2), ["ABCD", "CDEF"])

    def test_overlap_and_reconstruction_preserve_content_and_order(self) -> None:
        text = "0123456789abcdefghijklmnopqrstuvwxyz"
        chunk_size = 10
        overlap = 3
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

        for i in range(len(chunks) - 1):
            self.assertEqual(chunks[i][-overlap:], chunks[i + 1][:overlap])
            self.assertEqual(len(chunks[i]), chunk_size)

        reconstructed = chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:])
        self.assertEqual(reconstructed, text)

    def test_custom_chunk_size_and_zero_overlap(self) -> None:
        text = "abcdefghij"
        self.assertEqual(chunk_text(text, chunk_size=4, overlap=0), ["abcd", "efgh", "ij"])

    def test_default_parameters_with_long_text(self) -> None:
        text = "x" * 2200
        chunks = chunk_text(text)
        # step = 1000 - 200 = 800 -> [0:1000], [800:1800], [1600:2200]
        self.assertEqual([len(c) for c in chunks], [1000, 1000, 600])

    def test_invalid_chunk_size_raises(self) -> None:
        for bad_size in (0, -1, -100):
            with self.assertRaises(ValueError):
                chunk_text("hello", chunk_size=bad_size, overlap=0)

        for bad_type in (10.5, "10", None, True, False):
            with self.assertRaises(TypeError):
                chunk_text("hello", chunk_size=bad_type, overlap=0)  # type: ignore[arg-type]

        # Validation still runs when text is empty.
        with self.assertRaises(ValueError):
            chunk_text("", chunk_size=0, overlap=0)

    def test_invalid_overlap_raises(self) -> None:
        for bad_overlap in (-1, -50, 10, 15):
            with self.assertRaises(ValueError):
                chunk_text("hello world", chunk_size=10, overlap=bad_overlap)

        for bad_type in (2.5, "2", None, True, False):
            with self.assertRaises(TypeError):
                chunk_text("hello world", chunk_size=10, overlap=bad_type)  # type: ignore[arg-type]

    def test_non_string_input_raises_type_error(self) -> None:
        for bad_text in (None, 123, b"bytes", ["chunk"], {"text": "value"}):
            with self.assertRaises(TypeError):
                chunk_text(bad_text)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
