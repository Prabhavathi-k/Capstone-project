#!/usr/bin/env python3
"""Download the embedding model into models/ for offline / SSL-restricted use."""

import logging
import os
import sys
from pathlib import Path

# SSL env vars MUST be set before any huggingface_hub import.
os.environ.setdefault("HF_HUB_DISABLE_SSL_VERIFICATION", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    EMBEDDING_MODEL,
    HF_SSL_VERIFY,
    LOCAL_EMBEDDING_MODEL,
)
from utils.hf_utils import configure_huggingface, download_model_to_local  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    configure_huggingface(ssl_verify=HF_SSL_VERIFY, offline_only=False)
    local_dir = Path(LOCAL_EMBEDDING_MODEL)
    if (local_dir / "config.json").exists():
        print(f"Model already present at {local_dir}")
        return

    print(f"Downloading {EMBEDDING_MODEL} -> {local_dir}")
    download_model_to_local(
        model_id=EMBEDDING_MODEL,
        local_dir=local_dir,
        ssl_verify=HF_SSL_VERIFY,
    )
    print(f"Done. Model saved to {local_dir}")


if __name__ == "__main__":
    main()
