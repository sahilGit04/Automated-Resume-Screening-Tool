"""Local and Gemini API semantic similarity backends."""

from collections import OrderedDict
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import sys
from threading import Lock

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_setting

_WARNING: ContextVar[str | None] = ContextVar("embedding_warning", default=None)
_CACHE: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
_CACHE_LOCK = Lock()
_CACHE_LIMIT = 512


def embedding_similarity(resumes: list[str], jd: str) -> np.ndarray:
    """Return semantic scores, falling back to TF-IDF if embeddings fail."""
    _WARNING.set(None)
    if not resumes:
        return np.empty((0, 1), dtype=float)

    backend = str(get_setting("EMBEDDING_BACKEND", "local")).strip().lower()
    model_name = str(get_setting("EMBEDDING_MODEL", "all-MiniLM-L6-v2")).strip()
    try:
        if backend == "local":
            return _local_similarity(resumes, jd, model_name)
        if backend == "api":
            return _api_similarity(resumes, jd, model_name)
        raise ValueError("Unknown embedding backend.")
    except Exception as error:
        if backend == "api" and _is_quota_error(error):
            _WARNING.set(
                "Gemini embedding quota or rate limit reached; TF-IDF-only "
                "semantic similarity is being used."
            )
        else:
            _WARNING.set(
                "Semantic embeddings are unavailable; TF-IDF-only semantic "
                "similarity is being used."
            )
        return _tfidf_fallback(resumes, jd)


def get_embedding_warning() -> str | None:
    """Return the warning for the current screening call, if any."""
    return _WARNING.get()


def _local_similarity(resumes: list[str], jd: str, model_name: str) -> np.ndarray:
    """Encode resumes and the JD locally, then compare their vector directions."""
    if not model_name:
        raise ValueError("EMBEDDING_MODEL is empty.")
    model = _load_local_model(model_name)
    vectors = model.encode(
        [*resumes, jd], convert_to_numpy=True, show_progress_bar=False
    )
    return cosine_similarity(vectors[:-1], vectors[-1:])


@lru_cache(maxsize=1)
def _load_local_model(model_name: str):
    """Load the optional sentence-transformers package only for local mode."""
    if _has_streamlit_context():
        return _streamlit_local_model_loader()(model_name)
    return _create_local_model(model_name)


def _create_local_model(model_name: str):
    """Import and construct the sentence-transformer model on demand."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _streamlit_local_model_loader():
    """Return a Streamlit-cached loader for the local embedding model."""
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def load_model(model_name: str):
        """Reuse one model instance across Streamlit reruns."""
        return _create_local_model(model_name)

    return load_model


def _api_similarity(resumes: list[str], jd: str, model_name: str) -> np.ndarray:
    """Request configured API embeddings and compare each with the JD."""
    if not model_name:
        raise ValueError("EMBEDDING_MODEL is required when EMBEDDING_BACKEND=api.")
    api_key = str(get_setting("LLM_API_KEY", "")).strip()
    if not api_key:
        raise ValueError("LLM_API_KEY is required when EMBEDDING_BACKEND=api.")

    vectors = _get_api_embeddings([*resumes, jd], model_name, api_key)
    return cosine_similarity(vectors[:-1], vectors[-1:])


def _get_api_embeddings(
    texts: list[str], model_name: str, api_key: str
) -> np.ndarray:
    """Fetch missing vectors and reuse cached vectors for repeated text."""
    keys = [(model_name, sha256(text.encode("utf-8")).hexdigest()) for text in texts]
    missing: OrderedDict[tuple[str, str], str] = OrderedDict()
    with _CACHE_LOCK:
        for key, text in zip(keys, texts):
            if key in _CACHE:
                _CACHE.move_to_end(key)
            else:
                missing.setdefault(key, text)

    if missing:
        new_vectors = _request_api_embeddings(list(missing.values()), model_name, api_key)
        if len(new_vectors) != len(missing):
            raise ValueError("The embedding API returned an unexpected result count.")
        with _CACHE_LOCK:
            for key, vector in zip(missing, new_vectors):
                _CACHE[key] = tuple(float(value) for value in vector)
                _CACHE.move_to_end(key)
            while len(_CACHE) > _CACHE_LIMIT:
                _CACHE.popitem(last=False)

    with _CACHE_LOCK:
        vectors = [_CACHE[key] for key in keys]
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError("The embedding API returned inconsistent vector sizes.")
    return np.asarray(vectors, dtype=float)


def _request_api_embeddings(
    texts: list[str], model_name: str, api_key: str
) -> list[list[float]]:
    """Send one batch of text inputs to the Gemini embedding endpoint."""
    from google import genai
    from google.genai import types

    client = _get_genai_client(api_key)
    contents = [
        types.Content(parts=[types.Part.from_text(text=text)]) for text in texts
    ]
    response = client.models.embed_content(model=model_name, contents=contents)
    return [list(embedding.values) for embedding in response.embeddings or []]


@lru_cache(maxsize=1)
def _get_genai_client(api_key: str):
    """Return a cached Gemini client, using Streamlit caching when active."""
    if _has_streamlit_context():
        return _streamlit_genai_client_loader()(api_key)
    from google import genai

    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def _streamlit_genai_client_loader():
    """Return a Streamlit-cached factory for Gemini clients."""
    import streamlit as st
    from google import genai

    @st.cache_resource(show_spinner=False)
    def load_client(api_key: str):
        """Reuse a Gemini client with the supplied API key."""
        return genai.Client(api_key=api_key)

    return load_client


def _has_streamlit_context() -> bool:
    """Check whether code is running inside a Streamlit script rerun."""
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except ImportError:
        return False


def _tfidf_fallback(resumes: list[str], jd: str) -> np.ndarray:
    """Use word overlap as a semantic-score substitute when embeddings fail."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectors = TfidfVectorizer().fit_transform([*resumes, jd])
    return cosine_similarity(vectors[:-1], vectors[-1:])


def _is_quota_error(error: Exception) -> bool:
    """Recognize common provider quota and rate-limit errors."""
    status_code = getattr(error, "status_code", None)
    message = str(error).lower()
    return status_code == 429 or any(
        marker in message
        for marker in ("quota", "resource_exhausted", "rate limit", "429")
    )
