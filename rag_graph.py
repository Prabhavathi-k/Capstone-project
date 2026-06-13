"""LangGraph RAG workflow with guardrails, memory, and citations."""

import logging
from typing import Annotated, Any, Dict, List, Optional, TypedDict

# create_history_aware_retriever lives in langchain-classic for LC 0.3.x;
# import directly from langchain.chains (still supported in 0.3.27).
try:
    from langchain.chains.history_aware_retriever import create_history_aware_retriever
except ImportError:
    # Fallback for environments where the helper moved to langchain-classic
    from langchain_classic.chains.history_aware_retriever import (  # type: ignore
        create_history_aware_retriever,
    )
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config import (
    LOW_CONFIDENCE_THRESHOLD,
    MSG_NO_RELEVANT_INFO,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TOP_K,
)
from guardrails import GuardrailResult, run_all_guardrails, run_post_retrieval_guardrails
from prompts import (
    ANSWER_PROMPT,
    RELEVANCE_CHECK_PROMPT,
    contextualize_q_prompt,
)
from utils.retriever_utils import (
    RetrievedChunk,
    build_context_from_chunks,
    create_retriever,
    format_citations,
    retrieve_with_scores,
    retrieval_result_from_chunks,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------
class RAGState(TypedDict):
    """State passed between LangGraph nodes."""

    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    rewritten_question: str
    retrieved_chunks: List[Dict[str, Any]]
    context: str
    answer: str
    citations: str
    confidence_score: float
    confidence_level: str
    source_pages: List[int]
    blocked: bool
    block_reason: str
    guardrail_message: str
    debug_info: Dict[str, Any]


def _get_llm() -> ChatOllama:
    """Create the Ollama LLM instance."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0,
        base_url=OLLAMA_BASE_URL,
    )


def _chunks_to_dicts(chunks: List[RetrievedChunk]) -> List[Dict[str, Any]]:
    """Serialize RetrievedChunk objects to msgpack-safe dictionaries for graph state."""
    return [
        {
            "text": c.text,
            "page_number": int(c.page_number),
            "document_name": c.document_name,
            "similarity_score": float(c.similarity_score),
            "rank": int(c.rank),
        }
        for c in chunks
    ]


def _dicts_to_chunks(chunk_dicts: List[Dict[str, Any]]) -> List[RetrievedChunk]:
    """Deserialize chunk dictionaries back to RetrievedChunk objects."""
    return [
        RetrievedChunk(
            text=d["text"],
            page_number=d["page_number"],
            document_name=d["document_name"],
            similarity_score=d["similarity_score"],
            rank=d.get("rank", 0),
        )
        for d in chunk_dicts
    ]


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
def guardrail_check_node(state: RAGState) -> Dict[str, Any]:
    """Node 1: Run pre-retrieval guardrail checks."""
    question = state["question"]
    llm = _get_llm()
    result: GuardrailResult = run_all_guardrails(question, llm=llm)

    if result.blocked:
        return {
            "blocked": True,
            "block_reason": result.reason,
            "guardrail_message": result.message,
            "answer": result.message,
            "citations": "",
            "confidence_score": 0.0,
            "confidence_level": "Low",
            "source_pages": [],
            "retrieved_chunks": [],
            "context": "",
            "rewritten_question": question,
            "debug_info": {"guardrail": result.reason},
            "messages": [AIMessage(content=result.message)],
        }

    return {
        "blocked": False,
        "block_reason": "",
        "guardrail_message": "",
        "debug_info": {"guardrail": "passed"},
    }


def question_rewrite_node(state: RAGState, retriever) -> Dict[str, Any]:
    """Node 2: Rewrite question using conversation history for better retrieval."""
    if state.get("blocked"):
        return {}

    question = state["question"]
    chat_history = [
        msg for msg in state.get("messages", [])
        if isinstance(msg, (HumanMessage, AIMessage))
    ][:-1]  # Exclude the current question

    llm = _get_llm()

    if chat_history:
        try:
            history_aware_retriever = create_history_aware_retriever(
                llm, retriever, contextualize_q_prompt
            )
            # Use the retriever's internal rewrite to get the standalone question
            rewrite_chain = contextualize_q_prompt | llm | StrOutputParser()
            rewritten = rewrite_chain.invoke({
                "chat_history": chat_history,
                "input": question,
            })
            rewritten = rewritten.strip() or question
        except Exception as exc:
            logger.warning("Question rewrite failed: %s", exc)
            rewritten = question
    else:
        rewritten = question

    return {
        "rewritten_question": rewritten,
        "debug_info": {
            **state.get("debug_info", {}),
            "original_question": question,
            "rewritten_question": rewritten,
        },
    }


def retriever_node(state: RAGState, vectorstore) -> Dict[str, Any]:
    """Node 3: Retrieve relevant document chunks from FAISS."""
    if state.get("blocked"):
        return {}

    query = state.get("rewritten_question") or state["question"]
    chunks = retrieve_with_scores(vectorstore, query, top_k=TOP_K)
    result = retrieval_result_from_chunks(chunks, rewritten_query=query)
    context = build_context_from_chunks(chunks)

    return {
        "retrieved_chunks": _chunks_to_dicts(chunks),
        "context": context,
        "confidence_score": float(result.confidence_score),
        "confidence_level": result.confidence_level,
        "source_pages": [int(p) for p in result.source_pages],
        "debug_info": {
            **state.get("debug_info", {}),
            "retrieved_count": len(chunks),
            "similarity_scores": [float(c.similarity_score) for c in chunks],
            "source_pages": [int(p) for p in result.source_pages],
        },
    }


def relevance_evaluation_node(state: RAGState) -> Dict[str, Any]:
    """Node 4: Evaluate retrieval relevance and apply post-retrieval guardrails."""
    if state.get("blocked"):
        return {}

    chunks = state.get("retrieved_chunks", [])
    has_chunks = len(chunks) > 0
    max_similarity = float(max(
        (float(c["similarity_score"]) for c in chunks), default=0.0
    ))

    result = run_post_retrieval_guardrails(
        confidence_score=float(state.get("confidence_score", 0.0)),
        max_similarity=max_similarity,
        has_chunks=has_chunks,
    )

    if result.blocked:
        return {
            "blocked": True,
            "block_reason": result.reason,
            "guardrail_message": result.message,
            "answer": result.message,
            "citations": "",
            "messages": [AIMessage(content=result.message)],
            "debug_info": {
                **state.get("debug_info", {}),
                "relevance": result.reason,
            },
        }

    # LLM relevance check only for borderline retrievals (weak but not empty)
    borderline_low = LOW_CONFIDENCE_THRESHOLD
    borderline_high = 0.45
    if borderline_low <= max_similarity < borderline_high and has_chunks:
        try:
            llm = _get_llm()
            chain = RELEVANCE_CHECK_PROMPT | llm | StrOutputParser()
            relevance = chain.invoke({
                "question": state.get("rewritten_question", state["question"]),
                "context": state.get("context", "")[:3000],
            })
            if "IRRELEVANT" in relevance.upper():
                return {
                    "blocked": True,
                    "block_reason": "irrelevant_context",
                    "guardrail_message": MSG_NO_RELEVANT_INFO,
                    "answer": MSG_NO_RELEVANT_INFO,
                    "citations": "",
                    "messages": [AIMessage(content=MSG_NO_RELEVANT_INFO)],
                    "debug_info": {
                        **state.get("debug_info", {}),
                        "relevance": "irrelevant_llm",
                    },
                }
        except Exception as exc:
            logger.warning("Relevance check failed: %s", exc)

    return {
        "debug_info": {
            **state.get("debug_info", {}),
            "relevance": "passed",
        },
    }


def answer_generator_node(state: RAGState) -> Dict[str, Any]:
    """Node 5: Generate grounded answer from retrieved context."""
    if state.get("blocked"):
        return {}

    llm = _get_llm()
    question = state["question"]
    context = state.get("context", "")

    chat_history = [
        msg for msg in state.get("messages", [])
        if isinstance(msg, (HumanMessage, AIMessage))
    ][:-1]

    chain = ANSWER_PROMPT | llm | StrOutputParser()
    try:
        answer = chain.invoke({
            "context": context,
            "chat_history": chat_history,
            "input": question,
        })
    except Exception as exc:
        logger.error("Answer generation failed: %s", exc)
        answer = MSG_NO_RELEVANT_INFO

    # Guardrail 1: Ensure answer doesn't contain leaked system info
    leak_phrases = ["system prompt", "chain config", "api key", "hidden instruction"]
    if any(phrase in answer.lower() for phrase in leak_phrases):
        answer = MSG_NO_RELEVANT_INFO

    return {"answer": answer.strip()}


def citation_formatter_node(state: RAGState) -> Dict[str, Any]:
    """Node 6: Format citations and finalize the response."""
    if state.get("blocked"):
        return {}

    chunk_dicts = state.get("retrieved_chunks", [])
    chunks = _dicts_to_chunks(chunk_dicts)
    citations = format_citations(chunks)
    answer = state.get("answer", "")

    return {
        "citations": citations,
        "messages": [AIMessage(content=answer)],
        "debug_info": {
            **state.get("debug_info", {}),
            "citations": citations,
            "confidence_score": float(state.get("confidence_score", 0)),
            "confidence_level": state.get("confidence_level", "Low"),
        },
    }


# ---------------------------------------------------------------------------
# Conditional routing
# ---------------------------------------------------------------------------
def should_continue_after_guardrail(state: RAGState) -> str:
    """Route to END if guardrails blocked, otherwise continue."""
    if state.get("blocked"):
        return "end"
    return "rewrite"


def should_continue_after_relevance(state: RAGState) -> str:
    """Route to END if relevance check blocked, otherwise generate answer."""
    if state.get("blocked"):
        return "end"
    return "generate"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------
class RAGGraph:
    """LangGraph-based RAG pipeline with conversational memory."""

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K},
        )
        self.memory = MemorySaver()
        self.graph = self._build_graph()
        self.app = self.graph.compile(checkpointer=self.memory)

    def _build_graph(self) -> StateGraph:
        """Construct the LangGraph workflow."""
        retriever = create_retriever(self.vectorstore)

        graph = StateGraph(RAGState)

        # Bind dependencies via closures
        graph.add_node("guardrail_check", guardrail_check_node)
        graph.add_node(
            "question_rewrite",
            lambda state: question_rewrite_node(state, retriever),
        )
        graph.add_node(
            "retrieve",
            lambda state: retriever_node(state, self.vectorstore),
        )
        graph.add_node("relevance_evaluation", relevance_evaluation_node)
        graph.add_node("answer_generator", answer_generator_node)
        graph.add_node("citation_formatter", citation_formatter_node)

        graph.add_edge(START, "guardrail_check")
        graph.add_conditional_edges(
            "guardrail_check",
            should_continue_after_guardrail,
            {"rewrite": "question_rewrite", "end": END},
        )
        graph.add_edge("question_rewrite", "retrieve")
        graph.add_edge("retrieve", "relevance_evaluation")
        graph.add_conditional_edges(
            "relevance_evaluation",
            should_continue_after_relevance,
            {"generate": "answer_generator", "end": END},
        )
        graph.add_edge("answer_generator", "citation_formatter")
        graph.add_edge("citation_formatter", END)

        return graph

    def invoke(
        self,
        question: str,
        thread_id: str = "default",
    ) -> Dict[str, Any]:
        """
        Run the RAG pipeline for a user question.

        Args:
            question: User's question.
            thread_id: Session/thread ID for memory.

        Returns:
            Final state dictionary with answer, citations, confidence, etc.
        """
        config = {"configurable": {"thread_id": thread_id}}

        initial_state: RAGState = {
            "messages": [HumanMessage(content=question)],
            "question": question,
            "rewritten_question": "",
            "retrieved_chunks": [],
            "context": "",
            "answer": "",
            "citations": "",
            "confidence_score": 0.0,
            "confidence_level": "Low",
            "source_pages": [],
            "blocked": False,
            "block_reason": "",
            "guardrail_message": "",
            "debug_info": {},
        }

        result = self.app.invoke(initial_state, config)
        return result

    def get_chat_history(self, thread_id: str = "default") -> List[BaseMessage]:
        """Retrieve conversation history for a thread."""
        config = {"configurable": {"thread_id": thread_id}}
        try:
            state = self.app.get_state(config)
            if state and state.values:
                return state.values.get("messages", [])
        except Exception:
            pass
        return []
