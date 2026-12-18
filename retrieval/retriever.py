"""Real Role A retrieval API over sparse and dense saved indexes.

Public API:
    retrieve(query, k=3, topic=None)
    retrieve_with(query, k=3, topic=None, method=None, model_key=None, variant=None)
    list_topics()

Topic filtering is applied before top-k selection. Dense retrieval searches the
complete FAISS index and skips invalid -1/out-of-range indices. Query embeddings
are normalised and use inner product against the normalised FAISS vectors.
Heavy dependencies (FAISS and SentenceTransformers) are imported lazily.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import config
import numpy as np


logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def _load_metadata_cached(path_text: str, mtime_ns: int, file_size: int) -> tuple[dict[str, Any], ...]:
    """Load JSONL metadata with file-stat cache keys for rebuild invalidation."""
    del mtime_ns, file_size  # included in the cache key intentionally
    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"Retrieval metadata not found: {path}. Run the index builder first."
        )

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
            records.append(item)
    return tuple(records)


def _metadata_path(variant: str) -> Path:
    return Path(config.DATA_INDEX) / config.META_TEMPLATE.format(
        chunk_variant=variant
    )


def _load_metadata(variant: str) -> list[dict[str, Any]]:
    path = _metadata_path(variant)
    if not path.is_file():
        raise FileNotFoundError(
            f"Retrieval metadata not found: {path}. Run `python -m retrieval.build_index` first."
        )
    stat = path.stat()
    return list(
        _load_metadata_cached(str(path), int(stat.st_mtime_ns), int(stat.st_size))
    )


@lru_cache(maxsize=32)
def _load_joblib_cached(path_text: str, mtime_ns: int, file_size: int) -> Any:
    """Load a serialized sparse representation with rebuild-aware caching."""
    del mtime_ns, file_size
    import joblib

    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"Retrieval model not found: {path}. Run the index builder first."
        )
    return joblib.load(path)


def _load_joblib(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(
            f"Retrieval model not found: {path}. Run `python -m retrieval.build_index` first."
        )
    stat = path.stat()
    return _load_joblib_cached(str(path), int(stat.st_mtime_ns), int(stat.st_size))


@lru_cache(maxsize=16)
def _load_faiss_index_cached(path_text: str, mtime_ns: int, file_size: int):
    """Read a FAISS index, caching it until the file changes."""
    del mtime_ns, file_size
    import faiss

    path = Path(path_text)
    if not path.is_file():
        raise FileNotFoundError(
            f"FAISS index not found: {path}. Run the index builder first."
        )
    return faiss.read_index(str(path))


def _load_faiss_index(path: Path):
    if not path.is_file():
        raise FileNotFoundError(
            f"FAISS index not found: {path}. Run `python -m retrieval.build_index` first."
        )
    stat = path.stat()
    return _load_faiss_index_cached(str(path), int(stat.st_mtime_ns), int(stat.st_size))


@lru_cache(maxsize=4)
def _load_embedding_model(model_key: str, model_name: str, device: str):
    """Load one SentenceTransformer lazily and cache it per model/device."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


def _resolve_options(
    method: str | None,
    model_key: str | None,
    variant: str | None,
) -> tuple[str, str, str]:
    resolved_method = config.RETRIEVAL_METHOD if method is None else str(method)
    resolved_model_key = (
        config.PRIMARY_MODEL_KEY if model_key is None else str(model_key)
    )
    resolved_variant = (
        config.CHUNK_VARIANT_ACTIVE if variant is None else str(variant)
    )

    if resolved_method not in {"dense", "bm25", "tfidf"}:
        raise ValueError(
            f"Unsupported retrieval method {resolved_method!r}. "
            "Choose 'dense', 'bm25', or 'tfidf'."
        )
    if resolved_model_key not in config.EMBEDDING_KEY_TO_NAME:
        raise ValueError(
            f"Unknown model_key {resolved_model_key!r}. "
            f"Available keys: {sorted(config.EMBEDDING_KEY_TO_NAME)}"
        )
    if resolved_variant not in config.CHUNK_VARIANTS:
        raise ValueError(
            f"Unknown chunk variant {resolved_variant!r}. "
            f"Available variants: {sorted(config.CHUNK_VARIANTS)}"
        )

    return resolved_method, resolved_model_key, resolved_variant


def _dense_scores(
    query: str,
    metadata: list[dict[str, Any]],
    model_key: str,
    variant: str,
) -> dict[int, float]:
    """Return FAISS scores for every valid metadata index, skipping -1 IDs."""
    if not metadata:
        return {}

    index_path = Path(config.DATA_INDEX) / config.FAISS_INDEX_TEMPLATE.format(
        model_key=model_key,
        chunk_variant=variant,
    )
    index = _load_faiss_index(index_path)
    if int(getattr(index, "ntotal", 0)) <= 0:
        return {}

    model = _load_embedding_model(
        model_key,
        config.EMBEDDING_KEY_TO_NAME[model_key],
        config.DEVICE,
    )
    query_for_embedding = query
    if model_key == config.BGE_MODEL_KEY:
        query_for_embedding = config.BGE_QUERY_PREFIX + query

    query_embedding = model.encode(
        [query_for_embedding],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
    if query_embedding.ndim != 2 or query_embedding.shape[0] != 1:
        raise ValueError(
            f"Unexpected query embedding shape: {query_embedding.shape}"
        )

    import faiss

    faiss.normalize_L2(query_embedding)

    # Search the complete metadata-sized set, not just the requested top-k.
    # Topic filtering must happen before the final top-k selection (ADD-31).
    scores, indices = index.search(query_embedding, len(metadata))
    result: dict[int, float] = {}
    for score, raw_index in zip(scores[0], indices[0]):
        index_id = int(raw_index)
        if index_id == -1:  # FAISS pads with -1 when fewer vectors are available.
            continue
        if index_id < 0 or index_id >= len(metadata):
            continue
        result[index_id] = float(score)
    return result


def _sparse_scores(
    query: str,
    variant: str,
    method: str,
    expected_count: int,
) -> list[float]:
    """Compute one score for every chunk for TF-IDF or BM25."""
    if method == "tfidf":
        model_path = Path(config.DATA_INDEX) / config.TFIDF_TEMPLATE.format(
            chunk_variant=variant
        )
        assets = _load_joblib(model_path)
        vectorizer = assets["vectorizer"]
        matrix = assets["matrix"]
        query_vector = vectorizer.transform([query])
        sparse_scores = matrix @ query_vector.T
        scores = (
            sparse_scores.toarray().reshape(-1)
            if hasattr(sparse_scores, "toarray")
            else np.asarray(sparse_scores).reshape(-1)
        )
    else:
        model_path = Path(config.DATA_INDEX) / config.BM25_TEMPLATE.format(
            chunk_variant=variant
        )
        assets = _load_joblib(model_path)
        tokens = _tokenize_query(query)
        scores = np.asarray(assets["model"].get_scores(tokens)).reshape(-1)

    if len(scores) != expected_count:
        raise ValueError(
            f"{method} score count ({len(scores)}) does not match metadata "
            f"count ({expected_count}) for variant {variant!r}. Rebuild the index."
        )
    return [float(score) for score in scores]


def _tokenize_query(query: str) -> list[str]:
    import re

    return re.findall(config.BM25_TOKEN_PATTERN, query.casefold())


def retrieve_with(
    query: str,
    k: int = 3,
    topic: str | None = None,
    method: str | None = None,
    model_key: str | None = None,
    variant: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve ranked chunks with explicit retrieval-method/model/variant options.

    The metadata `topic` value is the final manual label (final_topic), falling
    back to weak_topic when final_topic is blank. Filtering is case-insensitive
    and applied before top-k ranking. The result's chunk_id/page/score are native
    Python int/int/float values as required by the shared Role A contract.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a str.")

    try:
        requested_k = int(k)
    except (TypeError, ValueError) as exc:
        raise TypeError("k must be an integer.") from exc

    if requested_k <= 0:
        logger.debug(
            "retrieve(q=%r, k=%d, topic=%r) -> %d chunks after filter",
            query,
            requested_k,
            topic,
            0,
        )
        return []
    if not query.strip():
        logger.debug(
            "retrieve(q=%r, k=%d, topic=%r) -> %d chunks after filter",
            query,
            requested_k,
            topic,
            0,
        )
        return []

    resolved_method, resolved_model_key, resolved_variant = _resolve_options(
        method, model_key, variant
    )
    metadata = _load_metadata(resolved_variant)
    if not metadata:
        logger.debug(
            "retrieve(q=%r, k=%d, topic=%r) -> %d chunks after filter",
            query,
            requested_k,
            topic,
            0,
        )
        return []

    if resolved_method == "dense":
        score_by_index = _dense_scores(
            query=query,
            metadata=metadata,
            model_key=resolved_model_key,
            variant=resolved_variant,
        )
    else:
        all_scores = _sparse_scores(
            query=query,
            variant=resolved_variant,
            method=resolved_method,
            expected_count=len(metadata),
        )
        score_by_index = {
            index: float(score) for index, score in enumerate(all_scores)
        }

    # Apply the topic predicate to the full metadata set BEFORE top-k.
    if topic is None:
        candidate_indices = [
            index for index in range(len(metadata)) if index in score_by_index
        ]
    else:
        requested_topic = str(topic).casefold()
        candidate_indices = [
            index
            for index in range(len(metadata))
            if index in score_by_index
            and str(metadata[index].get("topic", "")).casefold() == requested_topic
        ]

    # Deterministic tie-break: original metadata position ascending.
    ranked_indices = sorted(
        candidate_indices,
        key=lambda index: (-float(score_by_index[index]), index),
    )[:requested_k]

    results: list[dict[str, Any]] = []
    for index in ranked_indices:
        item = metadata[index]
        results.append(
            {
                "chunk_id": int(item["chunk_id"]),
                "source": str(item["source"]),
                "page": int(item["page"]),
                "topic": str(item["topic"]),
                "text": str(item["text"]),
                "score": float(score_by_index[index]),
            }
        )

    logger.debug(
        "retrieve(q=%r, k=%d, topic=%r) -> %d chunks after filter",
        query,
        requested_k,
        topic,
        len(results),
    )
    return results


def retrieve(
    query: str,
    k: int = 3,
    topic: str | None = None,
) -> list[dict[str, Any]]:
    """Thin wrapper using the active config defaults (without mutating config)."""
    return retrieve_with(
        query,
        k=k,
        topic=topic,
        method=config.RETRIEVAL_METHOD,
        model_key=config.PRIMARY_MODEL_KEY,
        variant=config.CHUNK_VARIANT_ACTIVE,
    )


def list_topics() -> list[str]:
    """List labels with at least one active-variant chunk, excluding Other."""
    metadata = _load_metadata(config.CHUNK_VARIANT_ACTIVE)
    topics = {
        str(item.get("topic", ""))
        for item in metadata
        if str(item.get("topic", "")).strip()
        and not bool(item.get("is_fallback_topic", False))
        and str(item.get("topic", "")).casefold() != "other"
    }
    return sorted(topics, key=str.casefold)


def clear_retrieval_caches() -> None:
    """Clear in-process model/index caches (useful after manual rebuilds)."""
    _load_metadata_cached.cache_clear()
    _load_joblib_cached.cache_clear()
    _load_faiss_index_cached.cache_clear()
    _load_embedding_model.cache_clear()
