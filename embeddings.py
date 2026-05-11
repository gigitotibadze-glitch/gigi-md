"""Gemini interface: embedding + chat generation.

All calls to the Google AI Studio API live here so the rest of the project
doesn't need to know about `google.genai`.

Free-tier-friendly: embeddings are cached on disk so partial progress survives
crashes/quota exhaustion. Re-running picks up where it left off.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

load_dotenv()
log = logging.getLogger(__name__)

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768  # Matryoshka-truncated output (native = 3072; supports 128..3072)
EMBED_BATCH = 50  # batch_embed = 1 API call per 50 docs
EMBED_SLEEP = 6.0  # seconds between successful batches (10 RPM cap)
RETRY_SLEEP = 20.0  # seconds to wait on 429 before retrying
CHAT_MODEL = "gemini-2.5-flash"

CACHE_PATH = Path("data/embeddings_cache.json")


@lru_cache(maxsize=1)
def gemini_client() -> genai.Client:
    """Single shared Gemini client; reads GEMINI_API_KEY from .env."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY missing or placeholder. "
            "Get a key at https://aistudio.google.com/apikey and put it in .env"
        )
    return genai.Client(api_key=key)


def _cache_key(text: str, task_type: str) -> str:
    h = hashlib.sha1(f"{EMBED_MODEL}|{EMBED_DIM}|{task_type}|{text}".encode("utf-8"))
    return h.hexdigest()


def _load_cache() -> dict[str, list[float]]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache: dict[str, list[float]]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def _embed_once(chunk: list[str], task_type: str):
    return gemini_client().models.embed_content(
        model=EMBED_MODEL,
        contents=chunk,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIM,
        ),
    )


def _embed_with_retry(chunk: list[str], task_type: str) -> list[list[float]]:
    """Embed one chunk; retry forever on 429 with a fixed 20s wait."""
    while True:
        try:
            resp = _embed_once(chunk, task_type)
            return [e.values for e in resp.embeddings]
        except genai_errors.ClientError as e:
            if e.code != 429:
                raise
            log.warning("Rate limited (429), waiting %.0fs...", RETRY_SLEEP)
            time.sleep(RETRY_SLEEP)


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed texts with on-disk caching + retry. Each call persists progress."""
    cache = _load_cache()
    result: list[list[float] | None] = [None] * len(texts)
    pending: list[tuple[int, str]] = []
    for i, t in enumerate(texts):
        key = _cache_key(t, task_type)
        if key in cache:
            result[i] = cache[key]
        else:
            pending.append((i, t))

    if pending:
        log.info("embedding %d new texts (cache hits: %d)", len(pending), len(texts) - len(pending))
        for start in range(0, len(pending), EMBED_BATCH):
            batch = pending[start:start + EMBED_BATCH]
            chunk_texts = [t for _, t in batch]
            vectors = _embed_with_retry(chunk_texts, task_type)
            for (idx, text), vec in zip(batch, vectors):
                result[idx] = vec
                cache[_cache_key(text, task_type)] = vec
            _save_cache(cache)  # persist after each successful batch
            done = min(start + EMBED_BATCH, len(pending))
            log.info("embedded %d/%d", done, len(pending))
            if done < len(pending):
                time.sleep(EMBED_SLEEP)

    return [v for v in result if v is not None]  # type: ignore[misc]


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed a batch of product documents (corpus side)."""
    return _embed(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    """Embed a single user query (query side)."""
    return _embed([text], "RETRIEVAL_QUERY")[0]


def generate_answer(query: str, context: str, system_prompt: str) -> str:
    """Run a single Gemini chat completion grounded on the retrieval context.

    Retries on transient 429 (rate-limited) and 5xx (server overloaded) errors.
    """
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            resp = gemini_client().models.generate_content(
                model=CHAT_MODEL,
                contents=f"User question: {query}\n\nProduct context:\n{context}",
                config=types.GenerateContentConfig(system_instruction=system_prompt),
            )
            return resp.text
        except (genai_errors.ClientError, genai_errors.ServerError) as e:
            code = getattr(e, "code", None)
            if code == 429 or (isinstance(code, int) and 500 <= code < 600):
                wait = RETRY_SLEEP * (attempt + 1)
                log.warning("Gemini chat %s, waiting %.0fs (attempt %d/5)...", code, wait, attempt + 1)
                time.sleep(wait)
                last_exc = e
                continue
            raise
    raise RuntimeError(f"Gemini chat failed after 5 retries: {last_exc}")
