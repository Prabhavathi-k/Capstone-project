"""PDF loading and processing utilities."""

import logging
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENT_NAME, MSG_CORRUPT_PDF, PDF_PATH

logger = logging.getLogger(__name__)


def load_pdf(pdf_path: str = str(PDF_PATH)) -> List[Document]:
    """
    Load a PDF document and enrich each page with metadata.

    Metadata stored per page:
        - page_number (1-indexed)
        - document_name
    """
    try:
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
    except FileNotFoundError:
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    except Exception as exc:
        logger.error("Failed to load PDF: %s", exc)
        raise ValueError(MSG_CORRUPT_PDF) from exc

    if not pages:
        raise ValueError(MSG_CORRUPT_PDF)

    for doc in pages:
        page_num = doc.metadata.get("page", 0)
        doc.metadata["page_number"] = page_num + 1  # Convert to 1-indexed
        doc.metadata["document_name"] = DOCUMENT_NAME

    return pages


def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Split documents into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        if "page_number" not in chunk.metadata:
            chunk.metadata["page_number"] = chunk.metadata.get("page", 0) + 1
        if "document_name" not in chunk.metadata:
            chunk.metadata["document_name"] = DOCUMENT_NAME

    return chunks


def get_document_text_sample(documents: List[Document], max_chars: int = 12000) -> str:
    """Return a representative text sample from documents for summarization."""
    combined = ""
    for doc in documents:
        combined += doc.page_content + "\n\n"
        if len(combined) >= max_chars:
            break
    return combined[:max_chars]
