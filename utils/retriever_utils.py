"""Retrieval utilities including similarity search and reranking."""

import logging
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from config import (
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MEDIUM_THRESHOLD,
    DOCUMENT_NAME,
    TOP_K,
)

logger = logging.getLogger(__name__)


def _py_float(value) -> float:
    """Convert numpy/scalar values to native Python float for msgpack serialization."""
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _py_int(value) -> int:
    """Convert numpy/scalar values to native Python int."""
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with metadata and scores."""

    text: str
    page_number: int
    document_name: str
    similarity_score: float
    rank: int = 0


@dataclass
class RetrievalResult:
    """Complete result from a retrieval operation."""

    chunks: List[RetrievedChunk] = field(default_factory=list)
    rewritten_query: str = ""
    confidence_score: float = 0.0
    confidence_level: str = "Low"
    source_pages: List[int] = field(default_factory=list)


def distance_to_similarity(distance: float) -> float:
    """
    Convert FAISS L2 distance to a similarity score in [0, 1].

    Uses LangChain's formula for normalized embeddings:
    distance 0 = identical, sqrt(2) = opposite.
    """
    d = _py_float(distance)
    return max(0.0, 1.0 - d / math.sqrt(2))


def similarity_to_confidence(similarities: List[float]) -> Tuple[float, str]:
    """
    Calculate confidence percentage and level from similarity scores.

    Returns:
        (confidence_percentage, confidence_level)
    """
    if not similarities:
        return 0.0, "Low"

    # Weighted average favouring top results
    weights = [1.0, 0.8, 0.6, 0.4, 0.2]
    weighted_sum = 0.0
    weight_total = 0.0
    for i, sim in enumerate(similarities):
        w = weights[i] if i < len(weights) else 0.1
        weighted_sum += sim * w
        weight_total += w

    avg_sim = weighted_sum / weight_total if weight_total > 0 else 0.0
    confidence = round(_py_float(avg_sim) * 100, 1)

    if confidence >= CONFIDENCE_HIGH_THRESHOLD:
        level = "High"
    elif confidence >= CONFIDENCE_MEDIUM_THRESHOLD:
        level = "Medium"
    else:
        level = "Low"

    return confidence, level


def rerank_chunks(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """
    Rerank retrieved chunks by similarity score (descending).

    Simple score-based reranking without an additional cross-encoder model.
    """
    sorted_chunks = sorted(chunks, key=lambda c: c.similarity_score, reverse=True)
    for i, chunk in enumerate(sorted_chunks):
        chunk.rank = i + 1
    return sorted_chunks


def retrieve_with_scores(
    vectorstore: FAISS,
    query: str,
    top_k: int = TOP_K,
) -> List[RetrievedChunk]:
    """
    Perform similarity search and return chunks with scores.

    Args:
        vectorstore: FAISS vector store instance.
        query: Search query string.
        top_k: Number of results to retrieve.

    Returns:
        List of RetrievedChunk objects.
    """
    try:
        # Prefer LangChain relevance scores (0–1) over raw L2 distances.
        if hasattr(vectorstore, "similarity_search_with_relevance_scores"):
            results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)
            use_relevance = True
        else:
            results = vectorstore.similarity_search_with_score(query, k=top_k)
            use_relevance = False
    except Exception as exc:
        logger.error("Retrieval failed: %s", exc)
        return []

    chunks: List[RetrievedChunk] = []
    for doc, score in results:
        similarity = _py_float(score) if use_relevance else distance_to_similarity(score)
        chunks.append(
            RetrievedChunk(
                text=doc.page_content,
                page_number=_py_int(
                    doc.metadata.get("page_number", doc.metadata.get("page", 0) + 1)
                ),
                document_name=doc.metadata.get("document_name", DOCUMENT_NAME),
                similarity_score=similarity,
            )
        )

    return rerank_chunks(chunks)


def build_context_from_chunks(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    if not chunks:
        return ""

    parts = []
    for chunk in chunks:
        parts.append(
            f"[Page {chunk.page_number}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


def get_source_pages(chunks: List[RetrievedChunk]) -> List[int]:
    """Extract unique sorted page numbers from retrieved chunks."""
    pages = sorted({chunk.page_number for chunk in chunks})
    return pages


def format_citations(chunks: List[RetrievedChunk]) -> str:
    """Format source citations for display."""
    if not chunks:
        return ""

    pages = get_source_pages(chunks)
    doc_name = chunks[0].document_name if chunks else DOCUMENT_NAME

    if len(pages) == 1:
        return f"{doc_name} - Page {pages[0]}"

    page_lines = "\n".join(f"Page {p}" for p in pages)
    return f"{doc_name}\n{page_lines}"


def create_retriever(vectorstore: FAISS, top_k: int = TOP_K) -> VectorStoreRetriever:
    """Create a LangChain retriever from a FAISS vector store."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )


def retrieval_result_from_chunks(
    chunks: List[RetrievedChunk],
    rewritten_query: str = "",
) -> RetrievalResult:
    """Build a RetrievalResult from a list of chunks."""
    similarities = [c.similarity_score for c in chunks]
    confidence, level = similarity_to_confidence(similarities)

    return RetrievalResult(
        chunks=chunks,
        rewritten_query=rewritten_query,
        confidence_score=confidence,
        confidence_level=level,
        source_pages=get_source_pages(chunks),
    )
