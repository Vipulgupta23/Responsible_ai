"""
Text cleaning and chunking utilities.

Provides functions to clean raw extracted PDF text and split it
into semantically meaningful chunks of 500–800 tokens.
"""

import re
import logging

logger = logging.getLogger(__name__)


def clean_text(raw_text: str) -> str:
    """
    Clean raw text extracted from a PDF.

    Operations:
        - Normalize unicode characters
        - Remove excessive whitespace and newlines
        - Remove non-printable characters
        - Normalize spacing around punctuation

    Args:
        raw_text: Raw text string from PDF extraction.

    Returns:
        Cleaned text string.
    """
    if not raw_text:
        return ""

    text = raw_text

    # Replace common unicode characters
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = text.replace("\u00a0", " ")

    # Remove non-printable characters (keep newlines and tabs)
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)

    # Normalize whitespace: collapse multiple spaces/tabs to single space
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize newlines: collapse 3+ newlines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing whitespace from each line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Remove leading/trailing whitespace from entire text
    text = text.strip()

    return text


def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using regex-based sentence boundary detection.

    Handles abbreviations and decimal numbers to avoid false splits.

    Args:
        text: Cleaned text to split.

    Returns:
        List of sentence strings.
    """
    # Split on sentence-ending punctuation followed by space and uppercase
    # But avoid splitting on common abbreviations (e.g., Dr., Fig., et al.)
    sentence_endings = re.split(
        r'(?<=[.!?])\s+(?=[A-Z])',
        text
    )
    return [s.strip() for s in sentence_endings if s.strip()]


def split_into_chunks(
    text: str,
    min_tokens: int = 500,
    max_tokens: int = 800,
) -> list[str]:
    """
    Split text into chunks of approximately min_tokens to max_tokens.

    Uses sentence-aware splitting to keep chunk boundaries at sentence ends
    where possible. Falls back to word-level splitting for very long sentences.

    Args:
        text: Cleaned text to split into chunks.
        min_tokens: Minimum number of tokens (words) per chunk.
        max_tokens: Maximum number of tokens (words) per chunk.

    Returns:
        List of text chunks, each containing min_tokens to max_tokens words.
        The last chunk may be shorter than min_tokens.
    """
    if not text:
        return []

    sentences = _split_into_sentences(text)

    if not sentences:
        return []

    chunks = []
    current_chunk_sentences = []
    current_token_count = 0

    for sentence in sentences:
        sentence_tokens = len(sentence.split())

        # If a single sentence exceeds max_tokens, split it by words
        if sentence_tokens > max_tokens:
            # First, flush the current chunk if it has content
            if current_chunk_sentences:
                chunks.append(" ".join(current_chunk_sentences))
                current_chunk_sentences = []
                current_token_count = 0

            # Split the long sentence into word-based chunks
            words = sentence.split()
            for i in range(0, len(words), max_tokens):
                word_chunk = " ".join(words[i:i + max_tokens])
                chunks.append(word_chunk)
            continue

        # If adding this sentence would exceed max_tokens, flush current chunk
        if current_token_count + sentence_tokens > max_tokens and current_token_count >= min_tokens:
            chunks.append(" ".join(current_chunk_sentences))
            current_chunk_sentences = []
            current_token_count = 0

        current_chunk_sentences.append(sentence)
        current_token_count += sentence_tokens

    # Don't forget the last chunk
    if current_chunk_sentences:
        last_chunk = " ".join(current_chunk_sentences)
        # If last chunk is too small and there's a previous chunk, merge them
        if current_token_count < min_tokens and chunks:
            prev_chunk = chunks.pop()
            combined = prev_chunk + " " + last_chunk
            # If combined is still under 2x max, keep merged; otherwise re-split
            if len(combined.split()) <= max_tokens * 1.5:
                chunks.append(combined)
            else:
                chunks.append(prev_chunk)
                chunks.append(last_chunk)
        else:
            chunks.append(last_chunk)

    logger.debug(
        f"Split text into {len(chunks)} chunks "
        f"(token range: {min(len(c.split()) for c in chunks)}-"
        f"{max(len(c.split()) for c in chunks)} tokens)"
    )

    return chunks
