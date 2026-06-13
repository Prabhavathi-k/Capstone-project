"""HuggingFace Hub configuration and local embedding model resolution."""

from __future__ import annotations

import logging
import os
import ssl
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def configure_huggingface(
    ssl_verify: bool,
    offline_only: bool,
) -> None:
    """
    Apply HuggingFace / requests SSL settings before any hub download.

    Corporate proxies often inject self-signed certificates; disabling SSL
    verification for huggingface.co is the standard workaround when a local
    model copy is unavailable.
    """
    if offline_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        logger.info("HuggingFace offline mode enabled (local/cache only).")
        return

    if not ssl_verify:
        os.environ["HF_HUB_DISABLE_SSL_VERIFICATION"] = "1"
        os.environ.pop("CURL_CA_BUNDLE", None)
        os.environ.pop("REQUESTS_CA_BUNDLE", None)
        os.environ.pop("SSL_CERT_FILE", None)

        try:
            ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
        except Exception:
            pass

        _patch_hf_hub_ssl()


def _patch_hf_hub_ssl() -> None:
    """Force huggingface_hub and requests to skip SSL certificate verification."""
    try:
        import requests
        import urllib3
        from huggingface_hub import configure_http_backend
        from huggingface_hub.utils._http import UniqueRequestIdAdapter

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        def _insecure_backend_factory() -> requests.Session:
            session = requests.Session()
            session.verify = False
            session.mount("http://", UniqueRequestIdAdapter())
            session.mount("https://", UniqueRequestIdAdapter())
            return session

        configure_http_backend(backend_factory=_insecure_backend_factory)
        logger.info("HuggingFace HTTP backend configured with SSL verification disabled.")
    except Exception as exc:
        logger.warning("Could not configure insecure HuggingFace backend: %s", exc)
        try:
            ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
        except Exception:
            pass


def _model_dir_ready(path: Path) -> bool:
    """Return True if a local sentence-transformers model directory is complete."""
    return path.is_dir() and (path / "config.json").exists()


def _find_hf_cache_model(model_id: str) -> Optional[Path]:
    """Locate a model inside the default HuggingFace hub cache."""
    cache_root = Path(
        os.getenv(
            "HF_HOME",
            os.path.join(os.path.expanduser("~"), ".cache", "huggingface"),
        )
    )
    hub_dir = cache_root / "hub"
    if not hub_dir.is_dir():
        return None

    repo_folder = f"models--{model_id.replace('/', '--')}"
    snapshots = hub_dir / repo_folder / "snapshots"
    if not snapshots.is_dir():
        return None

    for snap in sorted(snapshots.iterdir(), reverse=True):
        if _model_dir_ready(snap):
            return snap
    return None


def download_model_to_local(
    model_id: str,
    local_dir: Path,
    ssl_verify: bool,
) -> Path:
    """Download a sentence-transformers model into a project-local directory."""
    configure_huggingface(ssl_verify=ssl_verify, offline_only=False)
    local_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    logger.info("Downloading embedding model %s -> %s", model_id, local_dir)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.ot", "onnx/*", "openvino/*", "*.h5"],
    )
    return local_dir


def resolve_embedding_model(
    model_id: str,
    local_dir: Path,
    ssl_verify: bool,
    offline_only: bool,
) -> Tuple[str, bool]:
    """
    Resolve the embedding model path to use.

    Priority:
      1. Project-local copy (models/all-MiniLM-L6-v2)
      2. HuggingFace hub cache on disk
      3. Download into project-local copy (SSL verify controlled by config)
      4. Remote model id (last resort)

    Returns:
        (model_name_or_path, local_files_only)
    """
    configure_huggingface(ssl_verify=ssl_verify, offline_only=offline_only)

    if _model_dir_ready(local_dir):
        logger.info("Using local embedding model: %s", local_dir)
        return str(local_dir.resolve()), True

    cached = _find_hf_cache_model(model_id)
    if cached is not None:
        logger.info("Using cached embedding model: %s", cached)
        return str(cached.resolve()), True

    if offline_only:
        raise FileNotFoundError(
            f"Embedding model not found locally. Expected at: {local_dir}\n"
            "Run: python scripts/download_embedding_model.py"
        )

    # Attempt one-time download into the project models/ folder.
    try:
        download_model_to_local(model_id, local_dir, ssl_verify=ssl_verify)
        if _model_dir_ready(local_dir):
            logger.info("Downloaded embedding model to %s", local_dir)
            return str(local_dir.resolve()), True
    except Exception as exc:
        logger.warning("Local download failed (%s); trying remote model id.", exc)

    # Fall back to remote id (SSL already configured above).
    logger.info("Using remote embedding model id: %s", model_id)
    return model_id, False
