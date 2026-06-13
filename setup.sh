#!/usr/bin/env bash
# setup.sh – Create Python 3.11 environment and launch the HR Policy RAG app.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================"
echo " HR Policy RAG Assistant – Setup"
echo "============================================"

# ------------------------------------------------------------------
# 1. Create / activate Python 3.11 virtual environment
# ------------------------------------------------------------------
PYTHON_BIN=""

if command -v python3.11 &>/dev/null; then
    PYTHON_BIN="python3.11"
elif command -v conda &>/dev/null; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if ! conda env list | grep -qE '^ragbot\s'; then
        echo ">> Creating conda env 'ragbot' with Python 3.11..."
        conda create -n ragbot python=3.11 -y
    fi
    conda activate ragbot
    PYTHON_BIN="python"
else
    echo "ERROR: Python 3.11 not found. Install Python 3.11 or Anaconda first."
    exit 1
fi

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]]; then
    VENV_DIR="$PROJECT_DIR/venv"
    if [[ ! -d "$VENV_DIR" ]]; then
        echo ">> Creating venv at $VENV_DIR ..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    fi
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
    PYTHON_BIN="python"
fi

echo ">> Using Python: $($PYTHON_BIN --version)"

# ------------------------------------------------------------------
# 2. Install dependencies
# ------------------------------------------------------------------
echo ">> Upgrading pip..."
$PYTHON_BIN -m pip install --upgrade pip setuptools wheel

echo ">> Installing project dependencies..."
# Use --trusted-host to work around corporate SSL proxies that inject
# self-signed certificates (common cause of CERTIFICATE_VERIFY_FAILED).
$PYTHON_BIN -m pip install \
    --trusted-host pypi.org \
    --trusted-host files.pythonhosted.org \
    --trusted-host pypi.python.org \
    -r requirements.txt

# ------------------------------------------------------------------
# 3b. Download embedding model locally (SSL-safe, one-time)
# ------------------------------------------------------------------
if [[ "${EMBEDDINGS_ENABLED:-true}" != "false" ]]; then
    if [[ ! -f "$PROJECT_DIR/models/all-MiniLM-L6-v2/config.json" ]]; then
        echo ">> Downloading embedding model to models/ (SSL workaround enabled)..."
        export HF_SSL_VERIFY=false
        $PYTHON_BIN scripts/download_embedding_model.py \
            || echo ">> Warning: embedding model download failed (app will retry at startup)."
    else
        echo ">> Local embedding model already present."
    fi
fi

# ------------------------------------------------------------------
# 3. Verify critical imports
# ------------------------------------------------------------------
echo ">> Verifying imports..."
$PYTHON_BIN - <<'PYEOF'
import sys
errors = []
for mod in [
    "langchain_core",
    "langchain_ollama",
    "langchain_community",
    "langchain_huggingface",
    "langgraph",
    "faiss",
    "streamlit",
]:
    try:
        __import__(mod)
        print(f"  OK  {mod}")
    except Exception as exc:
        print(f"  FAIL {mod}: {exc}")
        errors.append(mod)

if errors:
    print(f"\nImport check failed for: {errors}")
    sys.exit(1)
print("\nAll critical imports OK.")
PYEOF

# ------------------------------------------------------------------
# 4. Pre-build vector index (optional, skips if already exists)
# ------------------------------------------------------------------
if [[ "${EMBEDDINGS_ENABLED:-true}" == "false" ]]; then
    echo ">> EMBEDDINGS_ENABLED=false – skipping vector index build."
elif [[ ! -f "$PROJECT_DIR/vectorstore/faiss_index/index.faiss" ]]; then
    echo ">> Building FAISS vector index (first run only)..."
    $PYTHON_BIN ingest.py || echo ">> Warning: vector index build failed (app will still start)."
else
    echo ">> Vector store already exists – skipping ingestion."
fi

# ------------------------------------------------------------------
# 5. Launch Streamlit
# ------------------------------------------------------------------
echo ">> Starting Streamlit app..."
echo "   Open http://localhost:8501 in your browser"
$PYTHON_BIN -m streamlit run app.py
