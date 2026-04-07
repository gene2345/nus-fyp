"""
PDF Parser for Law Insertion System.

Extracts text from legal PDF documents and chunks them by chapter boundaries.
Used by both the CLI entry point (insertion.py) and the platform (app.py).
"""

import re
from typing import List

import fitz  # PyMuPDF


# ============================================================================
# PDF Extraction & Chunking
# ============================================================================

def extract_text_and_chunk(
    pdf_file_path: str,
    start_page: int = 32,
    end_page: int = 87,
    min_chunk_size: int = 6500,
) -> List[str]:
    """
    Extract text from a PDF and split into chunks at chapter boundaries.

    Args:
        pdf_file_path: Path to the PDF file.
        start_page: First page to extract (1-indexed).
        end_page: Last page to extract (1-indexed).
        min_chunk_size: Minimum number of words per chunk before looking
                        for the next chapter boundary.

    Returns:
        List of text chunks, each starting at a chapter heading.
    """
    document = fitz.open(pdf_file_path)
    full_text = ""
    for page_num in range(start_page - 1, end_page):
        full_text += document.load_page(page_num).get_text()

    words = full_text.split()
    chunks: List[str] = []
    current_chunk_words: List[str] = []
    chapter_pattern = re.compile(r"CHAPTER\s+[IVXLCDM]+")

    i = 0

    # Skip words until the first chapter heading
    while i < len(words):
        if any(
            chapter_pattern.match(" ".join(words[i : i + k]))
            for k in range(1, 4)
            if i + k <= len(words)
        ):
            break
        i += 1

    # Chunk from the first chapter onward
    while i < len(words):
        current_chunk_words.append(words[i])

        if len(current_chunk_words) >= min_chunk_size:
            j = i + 1
            while j < len(words):
                if any(
                    chapter_pattern.match(" ".join(words[j : j + k]))
                    for k in range(1, 4)
                    if j + k <= len(words)
                ):
                    break
                j += 1

            current_chunk_words.extend(words[i + 1 : j])
            chunks.append(" ".join(current_chunk_words))
            current_chunk_words = []
            i = j - 1

        i += 1

    if current_chunk_words:
        chunks.append(" ".join(current_chunk_words))

    print(f"FOUND {len(chunks)} CHUNKS")
    return chunks
