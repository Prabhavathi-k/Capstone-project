# HR Policy Assistant

A production-style **Retrieval-Augmented Generation (RAG)** chatbot that answers employee HR policy questions strictly from a provided PDF document. Built with Python, Streamlit, LangChain, LangGraph, FAISS, HuggingFace Embeddings, and Ollama — fully local, no paid APIs required.

## Project Overview

The HR Policy Assistant ingests the `HR-Policy-Manual-Template.pdf`, creates vector embeddings, stores them in a FAISS index, and uses a LangGraph workflow to retrieve relevant context and generate grounded answers via Ollama's Llama 3 model.

Key capabilities:

- **Grounded answers** — responses are generated only from retrieved document chunks
- **Source citations** — every answer includes page-level references
- **Conversational memory** — follow-up questions are understood in context
- **Guardrails** — blocks prompt injection, out-of-scope queries, and low-confidence hallucinations
- **Confidence scoring** — retrieval similarity drives a High/Medium/Low confidence badge
- **Chat export** — download conversation history as TXT
- **Document summary** — generate an executive summary on demand

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────────────┐
│  Streamlit  │────▶│              LangGraph Workflow                   │
│    UI       │     │                                                   │
│  (app.py)   │     │  START → Guardrail → Rewrite → Retrieve →       │
└─────────────┘     │  Relevance → Generate → Citations → END          │
                    │                     │                             │
                    │              MemorySaver                          │
                    └─────────────────────┼─────────────────────────────┘
                                          │
                    ┌─────────────────────┼─────────────────────────────┐
                    │                     ▼                             │
                    │  ┌──────────┐  ┌──────────┐  ┌─────────────────┐ │
                    │  │  FAISS   │  │ HuggingFace│  │  Ollama        │ │
                    │  │ Vector   │  │ Embeddings │  │  llama3:8b     │ │
                    │  │ Store    │  │ MiniLM-L6  │  │  (local LLM)   │ │
                    │  └──────────┘  └──────────┘  └─────────────────┘ │
                    └───────────────────────────────────────────────────┘
```

### LangGraph Pipeline

| Step | Node | Description |
|------|------|-------------|
| 1 | Guardrail Check | Prompt injection, out-of-scope, confidential info |
| 2 | Question Rewrite | History-aware query reformulation |
| 3 | Retriever | FAISS similarity search (Top K=5) |
| 4 | Relevance Evaluation | Confidence check + LLM relevance filter |
| 5 | Answer Generator | Grounded response via ChatOllama |
| 6 | Citation Formatter | Page-level source attribution |

## Features

- PDF ingestion with page-level metadata
- FAISS vector store with persistent local index
- History-aware retrieval for follow-up questions
- Five guardrail layers (grounding, scope, injection, confidence, confidentiality)
- Confidence scoring (90–100 High, 70–89 Medium, <70 Low)
- Source citations with page numbers
- Conversational memory via LangGraph MemorySaver
- Suggested questions in sidebar
- Chat history export to `exports/`
- User feedback collection (helpful / not helpful)
- Retrieval debug panel
- Document summary generation
- Full error handling for missing PDF, Ollama, corrupt files

## Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running

### 1. Clone and set up the environment

```bash
cd Capstone_project
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 2. Configure environment (optional)

```bash
cp .env.example .env
# Edit .env if you need to change model names or paths
```

### 3. Place the PDF

Ensure the HR policy PDF is in the `data/` directory:

```
data/HR-Policy-Manual-Template.pdf
```

## Ollama Setup

### Install Ollama

Visit [https://ollama.com](https://ollama.com) and install for your platform.

### Pull the Llama 3 model

```bash
ollama pull llama3:8b
```

### Verify Ollama is running

```bash
ollama run llama3:8b
```

Type a test message and press `Ctrl+D` to exit.

### Confirm the model is available

```bash
ollama list
```

You should see `llama3:8b` in the list.

## Run Instructions

### Build the vector index (first run)

The index is created automatically on first startup, but you can pre-build it:

```bash
python ingest.py
```

### Launch the Streamlit app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Usage

1. Open the app in your browser
2. Click a suggested question or type your own
3. View the answer with source citations and confidence score
4. Ask follow-up questions — the assistant remembers context
5. Use **Generate Document Summary** for an overview
6. Use **Export Chat** to download the conversation

## Folder Structure

```
project/
│
├── app.py                  # Streamlit frontend
├── ingest.py               # PDF ingestion & FAISS indexing
├── rag_graph.py            # LangGraph RAG workflow
├── guardrails.py           # Guardrail checks
├── prompts.py              # Prompt templates
├── config.py               # Configuration constants
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── .env.example            # Environment variable template
│
├── data/
│   └── HR-Policy-Manual-Template.pdf
│
├── vectorstore/            # Persisted FAISS index (auto-created)
│
├── exports/                # Exported chat histories
│
├── feedback/               # User feedback logs
│
└── utils/
    ├── helpers.py          # General utilities
    ├── retriever_utils.py  # Retrieval & reranking
    └── pdf_utils.py        # PDF loading & chunking
```

## Screenshots

<!-- Add screenshots of the application here -->

| Home Screen | Chat with Citations | Debug Panel |
|-------------|--------------------:|------------:|
| _placeholder_ | _placeholder_ | _placeholder_ |

## Guardrails

| # | Guardrail | Trigger | Response |
|---|-----------|---------|----------|
| 1 | Grounded Responses | No relevant context | "I could not find relevant information..." |
| 2 | Out-of-Scope | Unrelated questions | "This assistant is designed to answer questions only..." |
| 3 | Prompt Injection | Jailbreak attempts | "I can only answer questions based on the assigned knowledge source..." |
| 4 | Hallucination Prevention | Low confidence retrieval | "I could not confidently locate the requested information..." |
| 5 | Confidential Info | System prompt / secrets requests | Same as prompt injection response |

## Future Improvements

- [ ] Cross-encoder reranking (e.g., `ms-marco-MiniLM-L-6-v2`)
- [ ] Multi-document support
- [ ] GPU-accelerated embeddings
- [ ] Streaming responses in the UI
- [ ] User authentication and role-based access
- [ ] Analytics dashboard for query patterns
- [ ] Docker containerization for one-command deployment
- [ ] Automated evaluation suite (RAGAS metrics)
- [ ] Voice input / output
- [ ] PDF upload via the UI for dynamic knowledge sources

## License

This project is for educational and capstone purposes.
