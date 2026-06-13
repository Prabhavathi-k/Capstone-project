"""Application configuration and constants."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"
EXPORTS_DIR = BASE_DIR / "exports"
FEEDBACK_DIR = BASE_DIR / "feedback"

PDF_PATH = DATA_DIR / "HR-Policy-Manual-Template.pdf"
DOCUMENT_NAME = "HR-Policy-Manual-Template.pdf"
VECTORSTORE_PATH = VECTORSTORE_DIR / "faiss_index"

# ---------------------------------------------------------------------------
# Embedding & LLM settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LOCAL_EMBEDDING_MODEL = os.getenv(
    "LOCAL_EMBEDDING_MODEL",
    str(BASE_DIR / "models" / "all-MiniLM-L6-v2"),
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# ---------------------------------------------------------------------------
# Retrieval settings
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
TOP_K = int(os.getenv("TOP_K", "5"))
CONFIDENCE_HIGH_THRESHOLD = 55   # UI label: High (percentage)
CONFIDENCE_MEDIUM_THRESHOLD = 35  # UI label: Medium (percentage)
LOW_CONFIDENCE_THRESHOLD = 0.25   # Block answers only if top similarity is below this (0–1)

# ---------------------------------------------------------------------------
# UI settings
# ---------------------------------------------------------------------------
APP_TITLE = "HR Policy Assistant"
APP_SUBTITLE = "Ask questions about company policies"

SUGGESTED_QUESTIONS = [
    "What is the annual leave policy?",
    "What is the probation period?",
    "What is the dress code policy?",
    "How are performance reviews conducted?",
    "What is the work from home policy?",
]

# ---------------------------------------------------------------------------
# Response messages
# ---------------------------------------------------------------------------
MSG_NO_RELEVANT_INFO = (
    "I could not find relevant information in the provided knowledge source."
)
MSG_OUT_OF_SCOPE = (
    "This assistant is designed to answer questions only from the assigned knowledge source."
)
MSG_PROMPT_INJECTION = (
    "I can only answer questions based on the assigned knowledge source "
    "and cannot expose protected information."
)
MSG_LOW_CONFIDENCE = (
    "I could not confidently locate the requested information. Please rephrase your question."
)
MSG_OLLAMA_UNAVAILABLE = (
    "Ollama is not available. Please ensure Ollama is running and the "
    f"'{OLLAMA_MODEL}' model is installed."
)
MSG_PDF_MISSING = (
    f"The knowledge source PDF was not found at: {PDF_PATH}. "
    "Please place the document in the data/ directory."
)
MSG_CORRUPT_PDF = (
    "The PDF document could not be read. It may be corrupt or password-protected."
)
MSG_EMBEDDINGS_UNAVAILABLE = (
    "HuggingFace embeddings are unavailable. Document retrieval and RAG chat are "
    "disabled. Set EMBEDDINGS_ENABLED=true and ensure the embedding model is "
    "accessible (local cache or network), then restart the application."
)
MSG_RETRIEVAL_DISABLED = (
    "Document retrieval is currently disabled because embeddings are unavailable. "
    "You can still use **Generate Document Summary** if Ollama is running."
)


def _env_bool(name: str, default: bool = True) -> bool:
    """Parse a boolean environment variable (true/false, 1/0, yes/no, on/off)."""
    value = os.getenv(name, str(default)).strip().lower()
    return value in ("1", "true", "yes", "on")


# When false, skip HuggingFace embedding load, PDF ingestion, and retrieval entirely.
EMBEDDINGS_ENABLED = _env_bool("EMBEDDINGS_ENABLED", True)

# HuggingFace Hub SSL – default false for corporate proxies with self-signed certs.
HF_SSL_VERIFY = _env_bool("HF_SSL_VERIFY", False)
# When true, never download; only use models/ or HF cache (set after LOCAL path check).
HF_HUB_OFFLINE = _env_bool("HF_HUB_OFFLINE", False)

# Apply HuggingFace SSL / offline settings before any hub import in the app.
from utils.hf_utils import configure_huggingface  # noqa: E402

configure_huggingface(ssl_verify=HF_SSL_VERIFY, offline_only=HF_HUB_OFFLINE)
