"""
PDF text extraction utilities.

Handles extracting raw text from PDF research papers using pypdf.
Includes error handling for corrupt or unreadable PDFs.
"""

import os
import logging
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from a single PDF file.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        Concatenated text from all pages of the PDF.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        Exception: For any other PDF reading errors.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    logger.info(f"Extracting text from: {os.path.basename(pdf_path)}")

    try:
        reader = PdfReader(pdf_path)
        text_parts = []

        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception as e:
                logger.warning(
                    f"Could not extract text from page {page_num + 1} "
                    f"of {os.path.basename(pdf_path)}: {e}"
                )

        full_text = "\n".join(text_parts)
        logger.debug(
            f"Extracted {len(full_text)} characters from "
            f"{os.path.basename(pdf_path)} ({len(reader.pages)} pages)"
        )
        return full_text

    except Exception as e:
        logger.error(f"Failed to read PDF {os.path.basename(pdf_path)}: {e}")
        raise


def extract_all_pdfs(data_dir: str) -> list[dict]:
    """
    Extract text from all PDF files in a directory.

    Args:
        data_dir: Path to the directory containing PDF files.

    Returns:
        List of dicts with keys: 'filename', 'text', 'document_id'.
        Skips any PDFs that fail extraction.
    """
    if not os.path.isdir(data_dir):
        raise NotADirectoryError(f"Data directory not found: {data_dir}")

    pdf_files = sorted([
        f for f in os.listdir(data_dir)
        if f.lower().endswith(".pdf")
    ])

    logger.info(f"Found {len(pdf_files)} PDF files in {data_dir}")

    documents = []
    failed_count = 0

    for idx, filename in enumerate(pdf_files, start=1):
        pdf_path = os.path.join(data_dir, filename)
        try:
            text = extract_text_from_pdf(pdf_path)
            if text.strip():
                doc_id = f"doc_{idx:03d}"
                documents.append({
                    "document_id": doc_id,
                    "filename": filename,
                    "text": text,
                })
                logger.info(
                    f"[{idx}/{len(pdf_files)}] {doc_id}: {filename} "
                    f"({len(text)} chars)"
                )
            else:
                logger.warning(f"No text extracted from {filename}, skipping.")
                failed_count += 1
        except Exception as e:
            logger.error(f"Skipping {filename} due to error: {e}")
            failed_count += 1

    logger.info(
        f"Extraction complete: {len(documents)} successful, "
        f"{failed_count} failed out of {len(pdf_files)} total"
    )
    return documents
