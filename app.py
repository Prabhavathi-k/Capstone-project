"""Streamlit frontend for the HR Policy RAG Assistant."""

import logging
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
from langchain_ollama import ChatOllama

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    DOCUMENT_NAME,
    EMBEDDING_MODEL,
    EMBEDDINGS_ENABLED,
    MSG_EMBEDDINGS_UNAVAILABLE,
    MSG_RETRIEVAL_DISABLED,
    OLLAMA_MODEL,
    PDF_PATH,
    SUGGESTED_QUESTIONS,
)
from ingest import VectorstoreInitResult, try_init_vectorstore, vectorstore_exists
from prompts import SUMMARY_PROMPT
from rag_graph import RAGGraph
from utils.helpers import (
    check_ollama_available,
    check_ollama_model_available,
    ensure_directories,
    export_chat_history,
    format_timestamp,
    get_ollama_status_message,
    load_feedback_stats,
    save_feedback,
    truncate_text,
)
from utils.pdf_utils import get_document_text_sample, load_pdf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading knowledge base...")
def load_vectorstore() -> VectorstoreInitResult:
    """
    Attempt vector store initialization without crashing the app.

    Embedding load failures are captured in the returned result object.
    """
    return try_init_vectorstore()


@st.cache_resource(show_spinner="Initializing RAG pipeline...")
def load_rag_graph(_vectorstore) -> RAGGraph:
    """Initialize the LangGraph RAG pipeline (cached). Requires a valid vector store."""
    return RAGGraph(_vectorstore)


@st.cache_data(show_spinner="Generating document summary...")
def generate_summary() -> str:
    """Generate an executive summary via Ollama (does not require embeddings)."""
    if not check_ollama_available() or not check_ollama_model_available():
        return get_ollama_status_message()

    try:
        pages = load_pdf()
        sample_text = get_document_text_sample(pages, max_chars=10000)
        llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
        chain = SUMMARY_PROMPT | llm
        response = chain.invoke({"context": sample_text})
        return response.content
    except Exception as exc:
        logger.error("Summary generation failed: %s", exc)
        return f"Failed to generate summary: {exc}"


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "session_id": str(uuid.uuid4())[:8],
        "chat_messages": [],
        "thread_id": f"thread_{uuid.uuid4().hex[:8]}",
        "question_count": 0,
        "summary": None,
        "summary_generated": False,
        "pending_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def add_message(
    role: str,
    content: str,
    citations: str = "",
    confidence: float = 0.0,
    confidence_level: str = "",
    source_pages: Optional[List[int]] = None,
    debug_info: Optional[Dict[str, Any]] = None,
    retrieved_chunks: Optional[List[Dict]] = None,
):
    """Append a message to the session chat history."""
    st.session_state.chat_messages.append({
        "role": role,
        "content": content,
        "citations": citations,
        "confidence": confidence,
        "confidence_level": confidence_level,
        "source_pages": source_pages or [],
        "debug_info": debug_info or {},
        "retrieved_chunks": retrieved_chunks or [],
        "timestamp": format_timestamp(),
        "message_id": str(uuid.uuid4())[:8],
    })


# ---------------------------------------------------------------------------
# UI components
# ---------------------------------------------------------------------------
def render_sidebar(
    vs_result: VectorstoreInitResult,
    rag_graph: Optional[RAGGraph],
):
    """Render the application sidebar."""
    vectorstore = vs_result.vectorstore

    with st.sidebar:
        st.header("📋 HR Policy Assistant")
        st.caption("Local RAG Chatbot")

        st.divider()
        st.subheader("System Info")

        doc_status = "✅ Loaded" if PDF_PATH.exists() else "❌ Missing"
        st.markdown(f"**Document:** {doc_status}")
        st.text(DOCUMENT_NAME)

        embed_status = "✅ Enabled" if vs_result.embeddings_available else "❌ Unavailable"
        st.markdown(f"**Embeddings:** {embed_status}")
        st.markdown(f"**Embedding Model:**\n`{EMBEDDING_MODEL}`")
        if not EMBEDDINGS_ENABLED:
            st.caption("EMBEDDINGS_ENABLED=false")

        st.markdown(f"**LLM:** `{OLLAMA_MODEL}`")

        if vs_result.embeddings_available and vectorstore is not None:
            vs_status = "✅ Ready" if vectorstore_exists() else "⚠️ In memory"
            chunk_count = vs_result.chunk_count
        elif vs_result.embeddings_available:
            vs_status = "⚠️ Not built"
            chunk_count = 0
        else:
            vs_status = "⏸️ Disabled"
            chunk_count = 0

        st.markdown(f"**Vector Store:** {vs_status}")
        st.text(f"Chunks indexed: {chunk_count}")

        ollama_ok = check_ollama_available() and check_ollama_model_available()
        ollama_status = "✅ Connected" if ollama_ok else "❌ Unavailable"
        st.markdown(f"**Ollama:** {ollama_status}")
        if not ollama_ok:
            st.warning(get_ollama_status_message())

        st.divider()
        st.subheader("Session Statistics")
        st.metric("Questions Asked", st.session_state.question_count)
        st.metric("Messages", len(st.session_state.chat_messages))

        feedback_stats = load_feedback_stats(st.session_state.session_id)
        col1, col2 = st.columns(2)
        col1.metric("👍 Helpful", feedback_stats["helpful"])
        col2.metric("👎 Not Helpful", feedback_stats["not_helpful"])

        st.divider()
        st.subheader("Suggested Questions")
        questions_disabled = rag_graph is None
        for question in SUGGESTED_QUESTIONS:
            if st.button(
                question,
                key=f"suggest_{question}",
                use_container_width=True,
                disabled=questions_disabled,
            ):
                st.session_state.pending_question = question
                st.rerun()

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.session_state.question_count = 0
            st.session_state.thread_id = f"thread_{uuid.uuid4().hex[:8]}"
            st.rerun()


def render_confidence_badge(confidence: float, level: str):
    """Display confidence score with color-coded badge."""
    if level == "High":
        color = "green"
    elif level == "Medium":
        color = "orange"
    else:
        color = "red"

    st.markdown(
        f"**Confidence:** :{color}[{confidence}%] ({level})"
    )


def render_assistant_message(msg: Dict[str, Any]):
    """Render an assistant message with citations and metadata."""
    st.markdown(msg["content"])

    if msg.get("citations"):
        st.markdown("**Source:**")
        st.info(msg["citations"])

    if msg.get("source_pages"):
        pages_str = ", ".join(str(p) for p in msg["source_pages"])
        st.caption(f"📄 Retrieved pages: {pages_str}")

    if msg.get("confidence"):
        render_confidence_badge(msg["confidence"], msg.get("confidence_level", "Low"))

    if msg.get("retrieved_chunks"):
        with st.expander("Retrieved Chunks Used"):
            for i, chunk in enumerate(msg["retrieved_chunks"], 1):
                st.markdown(
                    f"**Chunk {i}** (Page {chunk.get('page_number', '?')}, "
                    f"Score: {chunk.get('similarity_score', 0):.3f})"
                )
                st.text(truncate_text(chunk.get("text", ""), 400))

    if msg.get("debug_info"):
        with st.expander("🔍 Retrieval Debug Information"):
            debug = msg["debug_info"]
            if debug.get("original_question"):
                st.markdown(f"**Original Query:** {debug['original_question']}")
            if debug.get("rewritten_question"):
                st.markdown(f"**Rewritten Query:** {debug['rewritten_question']}")
            if debug.get("similarity_scores"):
                st.markdown("**Similarity Scores:**")
                for i, score in enumerate(debug["similarity_scores"], 1):
                    st.text(f"  Chunk {i}: {score:.4f}")
            if debug.get("guardrail"):
                st.markdown(f"**Guardrail:** {debug['guardrail']}")
            if debug.get("relevance"):
                st.markdown(f"**Relevance:** {debug['relevance']}")

    # Feedback buttons
    col1, col2, col3 = st.columns([1, 1, 6])
    msg_id = msg.get("message_id", "")
    with col1:
        if st.button("👍", key=f"up_{msg_id}"):
            save_feedback(
                msg_id, "helpful",
                session_id=st.session_state.session_id,
                answer=msg["content"],
            )
            st.toast("Thanks for your feedback!")
    with col2:
        if st.button("👎", key=f"down_{msg_id}"):
            save_feedback(
                msg_id, "not_helpful",
                session_id=st.session_state.session_id,
                answer=msg["content"],
            )
            st.toast("Feedback recorded.")


def render_chat_history():
    """Render all chat messages."""
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant_message(msg)
            else:
                st.markdown(msg["content"])
            st.caption(msg.get("timestamp", ""))


def process_question(question: str, rag_graph: Optional[RAGGraph]):
    """Process a user question through the RAG pipeline."""
    add_message("user", question)
    st.session_state.question_count += 1

    with st.chat_message("assistant"):
        if rag_graph is None:
            reply = MSG_RETRIEVAL_DISABLED
            add_message("assistant", reply)
            st.warning(reply)
            return

        with st.spinner("Searching policy documents..."):
            try:
                result = rag_graph.invoke(
                    question,
                    thread_id=st.session_state.thread_id,
                )
            except Exception as exc:
                logger.error("RAG pipeline error: %s", exc)
                error_msg = (
                    f"An error occurred while processing your question. "
                    f"Please try again. ({exc})"
                )
                add_message("assistant", error_msg)
                st.error(error_msg)
                return

        answer = result.get("answer", "No answer generated.")
        citations = result.get("citations", "")
        confidence = result.get("confidence_score", 0.0)
        confidence_level = result.get("confidence_level", "Low")
        source_pages = result.get("source_pages", [])
        debug_info = result.get("debug_info", {})
        retrieved_chunks = result.get("retrieved_chunks", [])

        add_message(
            "assistant",
            answer,
            citations=citations,
            confidence=confidence,
            confidence_level=confidence_level,
            source_pages=source_pages,
            debug_info=debug_info,
            retrieved_chunks=retrieved_chunks,
        )

        render_assistant_message(st.session_state.chat_messages[-1])


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main():
    """Main Streamlit application entry point."""
    ensure_directories()
    init_session_state()

    # Header
    st.title(f"📋 {APP_TITLE}")
    st.subheader(APP_SUBTITLE)

    # Attempt vector store init – never crash on embedding failure
    vs_result = load_vectorstore()
    rag_graph: Optional[RAGGraph] = None

    if not vs_result.embeddings_available or vs_result.vectorstore is None:
        if not EMBEDDINGS_ENABLED:
            st.info(
                "Embeddings are disabled (`EMBEDDINGS_ENABLED=false`). "
                "Document retrieval and RAG chat are off. "
                "Ollama document summary is still available.",
                icon="ℹ️",
            )
        else:
            warning_text = MSG_EMBEDDINGS_UNAVAILABLE
            if vs_result.error:
                warning_text += f"\n\n**Details:** `{vs_result.error}`"
                logger.warning("Embeddings/vector store unavailable: %s", vs_result.error)
            st.warning(warning_text, icon="⚠️")
    else:
        try:
            rag_graph = load_rag_graph(vs_result.vectorstore)
        except Exception as exc:
            logger.exception("RAG pipeline initialization failed: %s", exc)
            st.warning(
                f"Document retrieval is unavailable. RAG pipeline failed to start.\n\n"
                f"**Details:** `{type(exc).__name__}: {exc}`",
                icon="⚠️",
            )

    render_sidebar(vs_result, rag_graph)

    # Action buttons row
    col1, col2, col3 = st.columns([2, 2, 6])
    with col1:
        if st.button("📄 Generate Document Summary", use_container_width=True):
            st.session_state.summary_generated = True
    with col2:
        if st.button("💾 Export Chat", use_container_width=True):
            if st.session_state.chat_messages:
                filepath = export_chat_history(
                    st.session_state.chat_messages,
                    session_id=st.session_state.session_id,
                )
                st.success(f"Chat exported to: {filepath}")
            else:
                st.warning("No chat history to export.")

    # Document summary (Ollama-only – works without embeddings)
    if st.session_state.summary_generated:
        with st.expander("📄 Document Summary", expanded=True):
            with st.spinner("Generating summary..."):
                summary = generate_summary()
                st.markdown(summary)
                st.session_state.summary = summary

    st.divider()

    # Chat history
    render_chat_history()

    # Handle pending suggested question
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None
        process_question(question, rag_graph)
        st.rerun()

    # Chat input – disabled when retrieval is unavailable
    chat_placeholder = (
        "Ask a question about HR policies..."
        if rag_graph is not None
        else "Document retrieval unavailable – enable embeddings to chat"
    )
    if prompt := st.chat_input(chat_placeholder, disabled=rag_graph is None):
        if not check_ollama_available() or not check_ollama_model_available():
            st.error(get_ollama_status_message())
        else:
            process_question(prompt, rag_graph)
            st.rerun()


if __name__ == "__main__":
    main()
