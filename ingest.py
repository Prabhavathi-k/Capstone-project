"""PDF ingestion pipeline: load, chunk, embed, and persist FAISS index."""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import (
    EMBEDDING_MODEL,
    EMBEDDINGS_ENABLED,
    HF_HUB_OFFLINE,
    HF_SSL_VERIFY,
    LOCAL_EMBEDDING_MODEL,
    MSG_PDF_MISSING,
    PDF_PATH,
    VECTORSTORE_DIR,
    VECTORSTORE_PATH,
)
from utils.hf_utils import resolve_embedding_model
from utils.pdf_utils import load_pdf, split_documents

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingLoadResult:
    """Outcome of a HuggingFace embedding load attempt."""

    embeddings: Optional[HuggingFaceEmbeddings]
    available: bool
    error: Optional[str] = None
    model_path: Optional[str] = None


@dataclass
class VectorstoreInitResult:
    """Outcome of vector store initialization – never raises on embedding failure."""

    vectorstore: Optional[FAISS]
    embeddings_available: bool
    error: Optional[str] = None

    @property
    def chunk_count(self) -> int:
        if self.vectorstore is None:
            return 0
        return get_chunk_count(self.vectorstore)


def get_embeddings(
    model_name: str = EMBEDDING_MODEL,
    local_files_only: bool = False,
) -> HuggingFaceEmbeddings:
    """Create HuggingFace embedding model instance (raises on failure)."""
    model_kwargs: dict = {"device": "cpu"}
    if local_files_only:
        model_kwargs["local_files_only"] = True

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs={"normalize_embeddings": True},
    )


def try_load_embeddings(model_name: str = EMBEDDING_MODEL) -> EmbeddingLoadResult:
    """
    Attempt to load HuggingFace embeddings without raising.

    Resolves a local model path first, applies SSL workarounds for corporate
    networks, and performs a probe embed to catch deferred failures early.
    """
    if not EMBEDDINGS_ENABLED:
        logger.info("Embeddings skipped: EMBEDDINGS_ENABLED=false")
        return EmbeddingLoadResult(
            embeddings=None,
            available=False,
            error="Embeddings disabled via EMBEDDINGS_ENABLED=false",
        )

    local_dir = Path(LOCAL_EMBEDDING_MODEL)

    try:
        resolved_path, local_only = resolve_embedding_model(
            model_id=model_name,
            local_dir=local_dir,
            ssl_verify=HF_SSL_VERIFY,
            offline_only=HF_HUB_OFFLINE,
        )
        embeddings = get_embeddings(resolved_path, local_files_only=local_only)
        embeddings.embed_query("embedding health check")
        logger.info("Embeddings loaded from: %s (local_only=%s)", resolved_path, local_only)
        return EmbeddingLoadResult(
            embeddings=embeddings,
            available=True,
            model_path=resolved_path,
        )
    except Exception as exc:
        logger.exception(
            "Failed to load HuggingFace embeddings (model=%s, local=%s): %s",
            model_name,
            local_dir,
            exc,
        )
        hint = (
            " Run: python scripts/download_embedding_model.py"
            if not (local_dir / "config.json").exists()
            else ""
        )
        return EmbeddingLoadResult(
            embeddings=None,
            available=False,
            error=f"{type(exc).__name__}: {exc}.{hint}",
        )


def vectorstore_exists(path: Path = VECTORSTORE_PATH) -> bool:
    """Check if a persisted FAISS index exists."""
    index_file = path / "index.faiss"
    pkl_file = path / "index.pkl"
    return index_file.exists() and pkl_file.exists()


def create_vectorstore(
    pdf_path: Optional[str] = None,
    force_rebuild: bool = False,
) -> FAISS:
    """
    Create or load the FAISS vector store from the HR policy PDF.

    Raises if embeddings are disabled/unavailable or the PDF is missing.
    Used by the CLI entry point; the Streamlit app uses try_init_vectorstore().
    """
    if not EMBEDDINGS_ENABLED:
        raise RuntimeError("Embeddings are disabled (EMBEDDINGS_ENABLED=false).")

    embed_result = try_load_embeddings()
    if not embed_result.available or embed_result.embeddings is None:
        raise RuntimeError(
            embed_result.error or "HuggingFace embeddings could not be loaded."
        )

    pdf = Path(pdf_path) if pdf_path else PDF_PATH
    if not pdf.exists():
        raise FileNotFoundError(MSG_PDF_MISSING)

    embeddings = embed_result.embeddings

    if vectorstore_exists() and not force_rebuild:
        logger.info("Loading existing FAISS index from %s", VECTORSTORE_PATH)
        return FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    logger.info("Creating new FAISS index from %s", pdf)
    pages = load_pdf(str(pdf))
    chunks = split_documents(pages)
    logger.info("Created %d chunks from %d pages", len(chunks), len(pages))

    vectorstore = FAISS.from_documents(chunks, embeddings)
    save_vectorstore(vectorstore)
    return vectorstore


def try_init_vectorstore(
    pdf_path: Optional[str] = None,
    force_rebuild: bool = False,
) -> VectorstoreInitResult:
    """
    Initialize the vector store without crashing the application.

    Returns a result object; check ``embeddings_available`` before using retrieval.
    """
    if not EMBEDDINGS_ENABLED:
        logger.info("Vector store initialization skipped: EMBEDDINGS_ENABLED=false")
        return VectorstoreInitResult(
            vectorstore=None,
            embeddings_available=False,
            error="Embeddings disabled via EMBEDDINGS_ENABLED=false",
        )

    embed_result = try_load_embeddings()
    if not embed_result.available or embed_result.embeddings is None:
        logger.warning(
            "Vector store initialization skipped: embeddings unavailable (%s)",
            embed_result.error,
        )
        return VectorstoreInitResult(
            vectorstore=None,
            embeddings_available=False,
            error=embed_result.error,
        )

    pdf = Path(pdf_path) if pdf_path else PDF_PATH
    if not pdf.exists():
        logger.warning("Vector store initialization skipped: %s", MSG_PDF_MISSING)
        return VectorstoreInitResult(
            vectorstore=None,
            embeddings_available=True,
            error=MSG_PDF_MISSING,
        )

    embeddings = embed_result.embeddings

    try:
        if vectorstore_exists() and not force_rebuild:
            logger.info("Loading existing FAISS index from %s", VECTORSTORE_PATH)
            vectorstore = FAISS.load_local(
                str(VECTORSTORE_PATH),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            return VectorstoreInitResult(
                vectorstore=vectorstore,
                embeddings_available=True,
            )

        logger.info("Creating new FAISS index from %s", pdf)
        pages = load_pdf(str(pdf))
        chunks = split_documents(pages)
        logger.info("Created %d chunks from %d pages", len(chunks), len(pages))
        vectorstore = FAISS.from_documents(chunks, embeddings)
        save_vectorstore(vectorstore)
        return VectorstoreInitResult(
            vectorstore=vectorstore,
            embeddings_available=True,
        )
    except Exception as exc:
        logger.exception("Vector store initialization failed: %s", exc)
        return VectorstoreInitResult(
            vectorstore=None,
            embeddings_available=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def save_vectorstore(vectorstore: FAISS, path: Path = VECTORSTORE_PATH) -> None:
    """Persist FAISS index to disk."""
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(path))
    logger.info("Vector store saved to %s", path)


def delete_vectorstore(path: Path = VECTORSTORE_PATH) -> None:
    """Remove persisted vector store files."""
    if path.exists():
        shutil.rmtree(path)
        logger.info("Deleted vector store at %s", path)


def get_chunk_count(vectorstore: FAISS) -> int:
    """Return the number of vectors in the FAISS index."""
    return vectorstore.index.ntotal


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    result = try_init_vectorstore()
    if result.vectorstore is not None:
        print(f"Vector store ready with {result.chunk_count} chunks.")
    else:
        print(f"Vector store not available: {result.error}")
