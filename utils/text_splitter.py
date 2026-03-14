"""
utils/text_splitter.py
----------------------
Handles splitting of extracted text into smaller, overlapping chunks
suitable for embedding and retrieval. Uses LangChain's
RecursiveCharacterTextSplitter for intelligent splitting.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> List[Document]:
    """
    Split a large text string into smaller, overlapping chunks.

    The RecursiveCharacterTextSplitter tries to keep semantically related
    text together by splitting on paragraph breaks, newlines, sentences,
    and finally individual characters — in that order of preference.

    Args:
        text: The full text to split.
        chunk_size: Maximum number of characters per chunk (default: 1000).
        chunk_overlap: Number of overlapping characters between consecutive
                       chunks to preserve context (default: 200).

    Returns:
        A list of LangChain Document objects, each containing a chunk of text.

    Raises:
        ValueError: If the input text is empty or too short to split.
    """
    if not text or not text.strip():
        raise ValueError("Cannot split empty text. Please provide valid document text.")

    # Create the text splitter with the specified parameters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],  # Priority order for splits
        is_separator_regex=False,
    )

    # Split text into chunks and wrap them as Document objects
    chunks = text_splitter.create_documents([text])

    if not chunks:
        raise ValueError(
            "Text splitting produced no chunks. The input text may be too short."
        )

    return chunks
