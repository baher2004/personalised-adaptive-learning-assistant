"""Build TF-IDF, BM25, Sentence-Transformer, and FAISS indexes for Role A.

Stage 2a creates one sparse TF-IDF model, one BM25 model, and one dense FAISS
index per configured chunk variant. Dense indexes are created for each
configured embedding model. Topic labels are re-read from
`topic_labels_review.csv` at build time, so manual final_topic edits are applied
to the saved retrieval metadata without relying on older chunk JSONL labels.

FAISS stores L2-normalised vectors and uses inner product (cosine similarity
for normalised vectors). PyTorch and SentenceTransformers are imported only
inside the dense-index building path.
"""

from __future__ import annotations

import json
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import config
import numpy as np
import pandas as pd


FALLBACK_TOPIC = "Other"


def _set_seeds() -> None:
    """Set reproducible seeds without importing torch during module import."""
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    try:
        import torch

        torch.manual_seed(config.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.SEED)
    except Exception:
        # Sparse indexing does not require torch; dense encoding can still run
        # on CPU when torch is unavailable or CUDA initialization fails.
        pass



def _read_current_label_map() -> dict[tuple[str, int], str]:
    """Read only approved pages and their manually reviewed final topics."""

    labels_path = Path(config.TOPIC_LABELS_REVIEW_PATH)

    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Topic review CSV not found: {labels_path}. Run labeling first."
        )

    labels = pd.read_csv(
        labels_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    required = {"source", "page", "final_topic", "include_in_kb"}
    missing = required.difference(labels.columns)

    if missing:
        raise ValueError(
            f"{labels_path.name} is missing required columns: {sorted(missing)}"
        )

    labels = labels.copy()
    labels["source"] = labels["source"].astype(str).str.strip()
    labels["page"] = pd.to_numeric(
        labels["page"], errors="raise"
    ).astype(int)

    if (labels["page"] < 1).any():
        raise ValueError(
            "topic_labels_review.csv must use 1-based page numbers."
        )

    if labels.duplicated(["source", "page"]).any():
        raise ValueError(
            "topic_labels_review.csv contains duplicate (source, page) rows."
        )

    # Parse inclusion flags strictly.
    flags = labels["include_in_kb"].astype(str).str.strip().str.lower()

    invalid_flags = ~flags.isin({"true", "false", "1", "0", "yes", "no"})

    if invalid_flags.any():
        invalid_values = sorted(
            labels.loc[invalid_flags, "include_in_kb"].unique().tolist()
        )
        raise ValueError(
            f"Invalid include_in_kb values: {invalid_values}"
        )

    labels["include_in_kb_parsed"] = flags.isin(
        {"true", "1", "yes"}
    )

    # Keep only approved knowledge-base pages.
    included = labels[labels["include_in_kb_parsed"]].copy()

    if included.empty:
        raise ValueError("No approved pages found for indexing.")

    included["final_topic"] = (
        included["final_topic"].astype(str).str.strip()
    )

    empty_final = included["final_topic"].eq("")

    if empty_final.any():
        bad_pages = included.loc[
            empty_final, ["source", "page"]
        ].to_dict("records")

        raise ValueError(
            f"Approved pages have empty final_topic labels: {bad_pages[:10]}"
        )

    # Enforce the canonical project taxonomy.
    allowed_topics = set(config.TOPICS)

    invalid_topics = sorted(
        set(included["final_topic"]) - allowed_topics
    )

    if invalid_topics:
        raise ValueError(
            f"Invalid final_topic labels: {invalid_topics}. "
            f"Allowed topics: {sorted(allowed_topics)}"
        )

    page_to_label = {
        (str(row.source), int(row.page)): str(row.final_topic).strip()
        for row in included.itertuples(index=False)
    }

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    print("Indexing label loading completed.")
    print(f"Labels sourced from topic_labels_review.csv at {timestamp}.")
    print(f"Included pages: {len(page_to_label)}")
    print(f"Excluded pages: {len(labels) - len(included)}")
    print("Final topic distribution:")
    print(
        included["final_topic"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return page_to_label


def _read_chunks(variant: str) -> list[dict[str, Any]]:
    """Load one JSONL chunk variant and validate its stable identifiers."""
    chunk_path = (
        Path(config.DATA_PROCESSED)
        / config.CHUNKS_TEMPLATE.format(variant=variant)
    )
    if not chunk_path.is_file():
        raise FileNotFoundError(
            f"Chunk file not found: {chunk_path}. Run Stage 1b-ii chunking first."
        )

    chunks: list[dict[str, Any]] = []
    with chunk_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {chunk_path.name}, line {line_number}: {exc}"
                ) from exc

            required = {"chunk_id", "source", "page", "text"}
            missing = required.difference(chunk)
            if missing:
                raise ValueError(
                    f"Chunk line {line_number} in {chunk_path.name} is missing "
                    f"fields: {sorted(missing)}"
                )
            chunk["chunk_id"] = int(chunk["chunk_id"])
            chunk["page"] = int(chunk["page"])
            chunk["source"] = str(chunk["source"])
            chunk["text"] = str(chunk["text"])
            if chunk["page"] < 1:
                raise ValueError(
                    f"Chunk {chunk['chunk_id']} has a non-1-based page number."
                )
            if not chunk["text"].strip():
                raise ValueError(
                    f"Chunk {chunk['chunk_id']} in {variant} has empty text."
                )
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No chunks found in {chunk_path}.")

    chunks.sort(
        key=lambda item: (
            item["source"],
            item["page"],
            int(item["chunk_id"]),
        )
    )

    ids = [int(item["chunk_id"]) for item in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate chunk_id values in {chunk_path.name}.")

    return chunks


def _refresh_chunk_labels(
    chunks: list[dict[str, Any]],
    page_to_label: dict[tuple[str, int], str],
    variant: str,
) -> list[dict[str, Any]]:
    """Set topic from the current review CSV, not from stale chunk JSONL."""
    refreshed: list[dict[str, Any]] = []
    for original in chunks:
        chunk = dict(original)
        key = (str(chunk["source"]), int(chunk["page"]))
        if key not in page_to_label:
            raise ValueError(
                f"No manual-review label for chunk source/page {key!r}. "
                "Regenerate topic_labels_review.csv before indexing."
            )

        topic = page_to_label[key]
        chunk["topic"] = str(topic)
        chunk["is_fallback_topic"] = bool(
            topic.casefold() == FALLBACK_TOPIC.casefold()
        )
        chunk["chunk_id"] = int(chunk["chunk_id"])
        chunk["chunk_id_variant"] = str(variant)
        chunk["source"] = str(chunk["source"])
        chunk["page"] = int(chunk["page"])
        chunk["text"] = str(chunk["text"])
        if "merged_from_pages" in chunk:
            chunk["merged_from_pages"] = [
                int(page) for page in chunk["merged_from_pages"]
            ]
        refreshed.append(chunk)

    return refreshed


def _write_metadata(chunks: list[dict[str, Any]], variant: str) -> Path:
    """Write one canonical metadata JSONL per chunk variant."""
    config.DATA_INDEX.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(config.DATA_INDEX) / config.META_TEMPLATE.format(
        chunk_variant=variant
    )
    with metadata_path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return metadata_path


def _tokenize(text: str) -> list[str]:
    """Tokenize text consistently for the BM25 index and query."""
    return re.findall(config.BM25_TOKEN_PATTERN, text.casefold())


def _build_sparse_indexes(
    chunks: list[dict[str, Any]], variant: str
) -> dict[str, Path]:
    """Fit and serialize TF-IDF and BM25 representations for one variant."""
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer
    import joblib

    texts = [str(chunk["text"]) for chunk in chunks]

    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=tuple(config.TFIDF_NGRAM_RANGE),
        lowercase=True,
        sublinear_tf=config.TFIDF_SUBLINEAR_TF,
        dtype=np.float32,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(texts).tocsr()
    except ValueError as exc:
        raise ValueError(
            f"Cannot build TF-IDF for variant {variant!r}; check that chunk text "
            "contains at least one token usable by TfidfVectorizer."
        ) from exc

    bm25_corpus = [_tokenize(text) for text in texts]
    if not any(bm25_corpus):
        raise ValueError(
            f"Cannot build BM25 for variant {variant!r}; no tokens were extracted."
        )
    bm25 = BM25Okapi(bm25_corpus)

    config.DATA_INDEX.mkdir(parents=True, exist_ok=True)
    tfidf_path = Path(config.DATA_INDEX) / config.TFIDF_TEMPLATE.format(
        chunk_variant=variant
    )
    bm25_path = Path(config.DATA_INDEX) / config.BM25_TEMPLATE.format(
        chunk_variant=variant
    )

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "matrix": tfidf_matrix,
            "chunk_count": int(len(chunks)),
            "chunk_variant": str(variant),
        },
        tfidf_path,
        compress=3,
    )
    joblib.dump(
        {
            "model": bm25,
            "tokenized_corpus": bm25_corpus,
            "chunk_count": int(len(chunks)),
            "chunk_variant": str(variant),
        },
        bm25_path,
        compress=3,
    )

    return {"tfidf": tfidf_path, "bm25": bm25_path}


def _load_embedding_model(model_key: str):
    """Load a configured SentenceTransformer; called once per model key/build."""
    from sentence_transformers import SentenceTransformer

    model_name = config.EMBEDDING_KEY_TO_NAME[model_key]
    return SentenceTransformer(model_name, device=config.DEVICE)


def _build_dense_index(
    chunks: list[dict[str, Any]],
    variant: str,
    model_key: str,
    model: Any,
) -> Path:
    """Encode chunks, normalise vectors, and persist a FAISS inner-product index."""
    import faiss

    texts = [str(chunk["text"]) for chunk in chunks]
    embeddings = model.encode(
        texts,
        batch_size=int(config.EMBEDDING_BATCH_SIZE),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError(
            f"Unexpected embedding shape for {model_key}/{variant}: "
            f"{embeddings.shape}; expected ({len(chunks)}, dimension)."
        )
    if embeddings.shape[1] == 0:
        raise ValueError(f"Embedding dimension is zero for {model_key}/{variant}.")

    # Normalise explicitly even though SentenceTransformer was asked to do so.
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(int(embeddings.shape[1]))
    index.add(embeddings)

    config.DATA_INDEX.mkdir(parents=True, exist_ok=True)
    index_path = Path(config.DATA_INDEX) / config.FAISS_INDEX_TEMPLATE.format(
        model_key=model_key,
        chunk_variant=variant,
    )
    faiss.write_index(index, str(index_path))
    return index_path


def build_indexes(
    variants: list[str] | None = None,
    model_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Build all sparse and dense indexes for selected variants/model keys.

    By default this builds all configured chunk variants and both configured
    embedding models.  The current label-review CSV is loaded once at the start
    of the build and is the authoritative source of every metadata `topic`.
    """
    _set_seeds()

    selected_variants = (
        list(config.CHUNK_VARIANTS) if variants is None else list(variants)
    )
    selected_models = (
        list(config.EMBEDDING_KEY_TO_NAME)
        if model_keys is None
        else list(model_keys)
    )

    unknown_variants = sorted(set(selected_variants) - set(config.CHUNK_VARIANTS))
    if unknown_variants:
        raise ValueError(f"Unknown chunk variants: {unknown_variants}")
    unknown_models = sorted(set(selected_models) - set(config.EMBEDDING_KEY_TO_NAME))
    if unknown_models:
        raise ValueError(f"Unknown embedding model keys: {unknown_models}")
    if not selected_variants or not selected_models:
        raise ValueError("At least one chunk variant and one model key are required.")

    # Read the current label file before touching any index files.
    page_to_label = _read_current_label_map()

    dense_models: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for variant in selected_variants:
        print(f"\nBuilding indexes for chunk variant: {variant}")
        raw_chunks = _read_chunks(variant)
        chunks = _refresh_chunk_labels(raw_chunks, page_to_label, variant)

        metadata_path = _write_metadata(chunks, variant)
        sparse_paths = _build_sparse_indexes(chunks, variant)

        dense_paths: dict[str, str] = {}
        for model_key in selected_models:
            if model_key not in dense_models:
                print(
                    f"Loading embedding model {model_key}: "
                    f"{config.EMBEDDING_KEY_TO_NAME[model_key]}"
                )
                dense_models[model_key] = _load_embedding_model(model_key)

            index_path = _build_dense_index(
                chunks=chunks,
                variant=variant,
                model_key=model_key,
                model=dense_models[model_key],
            )
            dense_paths[model_key] = str(index_path)
            print(f"  Dense index saved: {index_path}")

        artifacts[variant] = {
            "metadata": str(metadata_path),
            "tfidf": str(sparse_paths["tfidf"]),
            "bm25": str(sparse_paths["bm25"]),
            "faiss": dense_paths,
        }
        summary_rows.append(
            {
                "variant": variant,
                "chunks": int(len(chunks)),
                "topics": int(len({chunk["topic"] for chunk in chunks})),
                "fallback_chunks": int(
                    sum(bool(chunk["is_fallback_topic"]) for chunk in chunks)
                ),
                "tfidf_features": int(
                    __import__("joblib").load(sparse_paths["tfidf"])["matrix"].shape[1]
                ),
            }
        )
        print(
            f"  Metadata: {metadata_path}\n"
            f"  TF-IDF:   {sparse_paths['tfidf']}\n"
            f"  BM25:     {sparse_paths['bm25']}"
        )

    summary = pd.DataFrame(summary_rows)
    print("\nIndex build summary:")
    print(summary.to_string(index=False))
    print(
        "WARNING: CHUNK_VARIANT_ACTIVE is now pinned after Stage 2a. "
        "Changing it invalidates all chunk_ids stored by Role B."
    )

    return {
        "summary": summary,
        "artifacts": artifacts,
        "variants": selected_variants,
        "model_keys": selected_models,
    }
