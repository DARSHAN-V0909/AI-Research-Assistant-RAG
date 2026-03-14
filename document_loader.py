"""
document_loader.py
------------------
Handles PDF file upload and text extraction.
Uses PyPDF2 to read pages from uploaded PDF files and return
the extracted text as a single string.
"""

from PyPDF2 import PdfReader
from typing import List
import streamlit as st


def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract all text content from a single PDF file.

    Args:
        pdf_file: A file-like object (e.g., Streamlit UploadedFile).

    Returns:
        A string containing all extracted text from the PDF.

    Raises:
        ValueError: If the PDF contains no extractable text.
    """
    try:
        reader = PdfReader(pdf_file)
        text = ""

        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        if not text.strip():
            raise ValueError(
                f"No extractable text found in '{pdf_file.name}'. "
                "The PDF may be scanned or image-based."
            )

        return text

    except Exception as e:
        if isinstance(e, ValueError):
            raise
        raise RuntimeError(f"Failed to read PDF '{pdf_file.name}': {str(e)}")


def load_multiple_pdfs(pdf_files: List) -> str:
    """
    Extract and concatenate text from multiple PDF files.

    Args:
        pdf_files: A list of file-like objects (e.g., from Streamlit file uploader).

    Returns:
        A single string containing text from all PDFs, separated by markers.

    Raises:
        ValueError: If no PDF files are provided or none contain text.
    """
    if not pdf_files:
        raise ValueError("No PDF files provided. Please upload at least one PDF.")

    all_text = ""
    successful_files = 0

    for pdf_file in pdf_files:
        try:
            text = extract_text_from_pdf(pdf_file)
            # Add a document separator for clarity
            all_text += f"\n\n{'='*50}\n"
            all_text += f"Source: {pdf_file.name}\n"
            all_text += f"{'='*50}\n\n"
            all_text += text
            successful_files += 1
        except (ValueError, RuntimeError) as e:
            st.warning(f"⚠️ Skipped file: {str(e)}")

    if successful_files == 0:
        raise ValueError(
            "Could not extract text from any of the uploaded PDFs. "
            "Please ensure your PDFs contain selectable text."
        )

    return all_text
