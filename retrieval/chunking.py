"""Deterministic, page-aware chunking for all configured Role A variants.

Word-based variants never cross page boundaries.  Slide-based chunks start as
one page per chunk; undersized pages are merged forward, with a trailing
undersized block merged backward when possible.  Each slide chunk is assigned
the topic label of its first page, and `merged_from_pages` records its members.

Chunk IDs are sequential within each variant, ordered by (source, page,
position).  IDs are variant-specific and are accompanied by chunk_id_variant.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config
import pandas as pd


FALLBACK_TOPIC = "Other"
LABEL_COLUMNS = {
    "page_id",
    "source",
    "page",
    "weak_topic",
    "final_topic",
    "include_in_kb",
}
PAGE_COLUMNS = {"page_id", "source", "page", "text"}


def _is_nonempty(value: Any) -> bool:
    return value is not None and not pd.isna(value) and str(value).strip() != ""



def _read_inputs() -> tuple[pd.DataFrame, dict[tuple[str, int], str]]:
    """Read cleaned pages and approved final topic labels."""

    pages_path = Path(config.CLEANED_PAGES_PATH)
    labels_path = Path(config.TOPIC_LABELS_REVIEW_PATH)

    if not pages_path.is_file():
        raise FileNotFoundError(
            f"Cleaned pages not found: {pages_path}. Run preprocessing first."
        )

    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Topic review CSV not found: {labels_path}. Run labeling first."
        )

    pages = pd.read_csv(pages_path, encoding="utf-8-sig")
    labels = pd.read_csv(
        labels_path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    missing_pages = PAGE_COLUMNS.difference(pages.columns)
    missing_labels = LABEL_COLUMNS.difference(labels.columns)

    if missing_pages:
        raise ValueError(
            f"cleaned_pages.csv missing columns: {sorted(missing_pages)}"
        )

    if missing_labels:
        raise ValueError(
            f"topic_labels_review.csv missing columns: {sorted(missing_labels)}"
        )

    if pages.empty:
        raise ValueError("cleaned_pages.csv contains no pages.")

    pages = pages.copy()
    labels = labels.copy()

    pages["source"] = pages["source"].astype(str).str.strip()
    pages["page"] = pd.to_numeric(
        pages["page"], errors="raise"
    ).astype(int)
    pages["page_id"] = pages["page_id"].astype(str).str.strip()

    labels["source"] = labels["source"].astype(str).str.strip()
    labels["page"] = pd.to_numeric(
        labels["page"], errors="raise"
    ).astype(int)
    labels["page_id"] = labels["page_id"].astype(str).str.strip()

    if (pages["page"] < 1).any() or (labels["page"] < 1).any():
        raise ValueError("All page numbers must be 1-based positive integers.")

    if pages["page_id"].duplicated().any():
        raise ValueError("cleaned_pages.csv contains duplicate page_id values.")

    if pages.duplicated(["source", "page"]).any():
        raise ValueError("cleaned_pages.csv contains duplicate source/page pairs.")

    if labels["page_id"].duplicated().any():
        raise ValueError("topic_labels_review.csv contains duplicate page_id values.")

    if labels.duplicated(["source", "page"]).any():
        raise ValueError("topic_labels_review.csv contains duplicate source/page pairs.")

    # Parse include_in_kb strictly. Do not silently interpret unknown values.
    normalized_flags = labels["include_in_kb"].astype(str).str.strip().str.lower()

    invalid_flags = ~normalized_flags.isin({"true", "false", "1", "0", "yes", "no"})

    if invalid_flags.any():
        invalid_values = sorted(
            labels.loc[invalid_flags, "include_in_kb"].unique().tolist()
        )
        raise ValueError(
            f"Invalid include_in_kb values: {invalid_values}. "
            "Expected true/false."
        )

    labels["include_in_kb_parsed"] = normalized_flags.isin(
        {"true", "1", "yes"}
    )

    # Only approved pages are allowed into the knowledge base.
    included_labels = labels[labels["include_in_kb_parsed"]].copy()

    if included_labels.empty:
        raise ValueError("No pages are approved for the knowledge base.")

    # Every included page must have an explicitly reviewed final topic.
    included_labels["final_topic"] = (
        included_labels["final_topic"].astype(str).str.strip()
    )

    missing_final = included_labels["final_topic"].eq("")

    if missing_final.any():
        bad_pages = included_labels.loc[
            missing_final, ["source", "page", "page_id"]
        ].to_dict("records")

        raise ValueError(
            "Included pages have empty final_topic labels: "
            f"{bad_pages[:10]}"
        )

    # Final topic labels must use the canonical project taxonomy.
    allowed_topics = set(config.TOPICS)

    invalid_topics = sorted(
        set(included_labels["final_topic"]) - allowed_topics
    )

    if invalid_topics:
        raise ValueError(
            f"Invalid final_topic labels: {invalid_topics}. "
            f"Allowed topics: {sorted(allowed_topics)}"
        )

    # Build lookup using only approved pages.
    label_lookup = included_labels.set_index(
        ["source", "page"], drop=False
    )

    included_keys = set(
        zip(included_labels["source"], included_labels["page"])
    )

    page_keys = set(zip(pages["source"], pages["page"]))

    missing_pages_in_cleaned = included_keys - page_keys

    if missing_pages_in_cleaned:
        raise ValueError(
            "Approved pages missing from cleaned_pages.csv: "
            f"{sorted(missing_pages_in_cleaned)[:10]}"
        )

    # Keep only pages explicitly approved for the knowledge base.
    pages = pages[
        pages.apply(
            lambda row: (row["source"], int(row["page"])) in included_keys,
            axis=1,
        )
    ].copy()

    page_to_topic: dict[tuple[str, int], str] = {}

    for row in pages[["page_id", "source", "page"]].itertuples(index=False):
        key = (str(row.source), int(row.page))

        if key not in label_lookup.index:
            raise ValueError(
                f"No approved label row for source/page {key!r}."
            )

        label_row = label_lookup.loc[key]

        if str(row.page_id) != str(label_row["page_id"]):
            raise ValueError(
                f"page_id mismatch for source/page {key!r}: "
                f"cleaned={row.page_id!r}, "
                f"labels={label_row['page_id']!r}"
            )

        topic = str(label_row["final_topic"]).strip()
        page_to_topic[key] = topic

    # Load reviewed descriptions for visual-only lecture content.
    visual_path = pages_path.parent / "page_visual_descriptions.jsonl"

    if not visual_path.is_file():
        raise FileNotFoundError(
            f"Visual descriptions file not found: {visual_path}"
        )

    expected_page_ids = {
        (str(row.source), int(row.page)): str(row.page_id)
        for row in pages[["source", "page", "page_id"]].itertuples(index=False)
    }

    visual_descriptions = {}

    with visual_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {visual_path}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} must contain a JSON object."
                )

            try:
                source = str(record["source"]).strip()
                page = int(record["page"])
                page_id = str(record["page_id"]).strip()
                topic = str(record["topic"]).strip()
                description = str(record["description"]).strip()
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Missing or invalid fields on line {line_number} "
                    f"of {visual_path}"
                ) from exc

            key = (source, page)

            if not source or page < 1 or not description:
                raise ValueError(
                    f"Invalid visual description on line {line_number}."
                )

            if key in visual_descriptions:
                raise ValueError(
                    f"Duplicate visual description for {key!r}."
                )

            if key not in page_to_topic:
                raise ValueError(
                    f"Visual description references an unapproved page: {key!r}"
                )

            if key not in expected_page_ids:
                raise ValueError(
                    f"Visual description page is missing from cleaned pages: {key!r}"
                )

            if page_id != expected_page_ids[key]:
                raise ValueError(
                    f"page_id mismatch for visual description {key!r}: "
                    f"file={page_id!r}, cleaned={expected_page_ids[key]!r}"
                )

            if topic != page_to_topic[key]:
                raise ValueError(
                    f"Topic mismatch for visual description {key!r}: "
                    f"file={topic!r}, approved={page_to_topic[key]!r}"
                )

            visual_descriptions[key] = {
                "description": description,
                "reference": str(record.get("reference", "")).strip(),
            }

    pages["chunk_text_for_page"] = (
        pages["text"].fillna("").astype(str)
    )

    for key, visual_record in visual_descriptions.items():
        source, page = key
        mask = (
            (pages["source"] == source)
            & (pages["page"] == page)
        )

        current_text = str(
            pages.loc[mask, "chunk_text_for_page"].iloc[0]
        ).strip()

        addition = (
            "Visual content description: "
            + visual_record["description"]
        )

        if visual_record["reference"]:
            addition += (
                "\nVisual reference: "
                + visual_record["reference"]
            )

        combined_text = (
            current_text + "\n\n" + addition
            if current_text
            else addition
        )

        pages.loc[mask, "chunk_text_for_page"] = combined_text

    print(
        f"Visual descriptions loaded: {len(visual_descriptions)}"
    )
    for source, page in sorted(visual_descriptions):
        print(f"  Added visual description: {source}, page {page}")

    pages = pages.sort_values(
        ["source", "page"], kind="stable"
    ).reset_index(drop=True)

    if len(pages) != len(included_labels):
        raise ValueError(
            "Included page count mismatch: "
            f"cleaned pages={len(pages)}, "
            f"approved labels={len(included_labels)}"
        )

    print("Approved page-label loading completed.")
    print(f"Included pages: {len(pages)}")
    print(f"Excluded pages: {len(labels) - len(included_labels)}")
    print("Final topic distribution:")
    print(
        included_labels["final_topic"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return pages, page_to_topic



def _base_chunk(
    source: str,
    page: int,
    topic: str,
    text: str,
    variant: str,
) -> dict[str, Any]:
    """Create a chunk record with contract-compatible native Python types."""
    return {
        "chunk_id": -1,  # assigned deterministically after sorting
        "chunk_id_variant": str(variant),
        "source": str(source),
        "page": int(page),
        "topic": str(topic),
        "is_fallback_topic": bool(topic.casefold() == FALLBACK_TOPIC.casefold()),
        "text": str(text),
    }


def _build_word_variant(
    pages: pd.DataFrame,
    page_to_topic: dict[tuple[str, int], str],
    variant: str,
    size: int,
    overlap: int,
) -> list[tuple[str, int, int, dict[str, Any]]]:
    """Build page-contained sliding word windows; position is the word offset."""
    if size <= 0:
        raise ValueError(f"Chunk size for {variant!r} must be positive.")
    if overlap < 0 or overlap >= size:
        raise ValueError(
            f"Overlap for {variant!r} must satisfy 0 <= overlap < size; "
            f"received size={size}, overlap={overlap}."
        )

    step = size - overlap
    records: list[tuple[str, int, int, dict[str, Any]]] = []
    for row in pages.itertuples(index=False):
        source = str(row.source)
        page = int(row.page)
        words = str(row.chunk_text_for_page).split()
        if not words:
            continue
        topic = page_to_topic[(source, page)]
        position = 0
        while position < len(words):
            end = min(position + size, len(words))
            chunk_text = " ".join(words[position:end])
            chunk = _base_chunk(source, page, topic, chunk_text, variant)
            records.append((source, page, position, chunk))
            if end >= len(words):
                break
            position += step
    return records


def _split_contiguous_segments(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split one source into physically consecutive retained-page segments."""
    if not rows:
        return []
    segments: list[list[dict[str, Any]]] = []
    current = [rows[0]]
    for row in rows[1:]:
        previous_page = int(current[-1]["page"])
        current_page = int(row["page"])
        if current_page == previous_page + 1:
            current.append(row)
        else:
            segments.append(current)
            current = [row]
    segments.append(current)
    return segments


def _group_slide_segment(
    segment: list[dict[str, Any]],
    variant: str,
) -> list[tuple[str, int, int, dict[str, Any]]]:
    """Group short pages forward; merge a short trailing group backward."""
    min_words = int(config.MIN_CHUNK_WORDS)
    if min_words <= 0:
        raise ValueError("MIN_CHUNK_WORDS must be positive.")

    groups: list[list[dict[str, Any]]] = []
    index = 0
    while index < len(segment):
        page_words = len(str(segment[index]["text"]).split())
        if page_words >= min_words:
            groups.append([segment[index]])
            index += 1
            continue

        # An undersized page is merged with following physically adjacent pages
        # until the combined block reaches MIN_CHUNK_WORDS or the segment ends.
        group: list[dict[str, Any]] = []
        combined_words = 0
        while index < len(segment) and combined_words < min_words:
            current = segment[index]
            group.append(current)
            combined_words += len(str(current["text"]).split())
            index += 1

        if combined_words < min_words and groups:
            # A trailing undersized remainder is merged into the previous block.
            groups[-1].extend(group)
        else:
            # If the entire segment is short, retain it as one chunk; dropping
            # it would lose lecture content and there is no previous block.
            groups.append(group)

    records: list[tuple[str, int, int, dict[str, Any]]] = []
    for position, group in enumerate(groups):
        first = group[0]
        source = str(first["source"])
        start_page = int(first["page"])
        topic = str(first["topic"])
        combined_text = "\n".join(
            str(item["text"]).strip() for item in group if str(item["text"]).strip()
        )
        chunk = _base_chunk(source, start_page, topic, combined_text, variant)
        chunk["merged_from_pages"] = [int(item["page"]) for item in group]
        records.append((source, start_page, position, chunk))
    return records


def _build_slide_variant(
    pages: pd.DataFrame,
    page_to_topic: dict[tuple[str, int], str],
    variant: str,
) -> list[tuple[str, int, int, dict[str, Any]]]:
    """Create one chunk per page, merging undersized adjacent pages."""
    all_records: list[tuple[str, int, int, dict[str, Any]]] = []
    for source, source_pages in pages.groupby("source", sort=True):
        rows: list[dict[str, Any]] = []
        for page_row in source_pages.itertuples(index=False):
            page = int(page_row.page)
            rows.append(
                {
                    "source": str(source),
                    "page": page,
                    "topic": page_to_topic[(str(source), page)],
                    "text": str(page_row.chunk_text_for_page),
                }
            )
        for segment in _split_contiguous_segments(rows):
            all_records.extend(_group_slide_segment(segment, variant))
    return all_records


def _assign_ids(
    records: list[tuple[str, int, int, dict[str, Any]]], variant: str
) -> list[dict[str, Any]]:
    """Sort by source/page/position and assign sequential variant-specific IDs."""
    records.sort(key=lambda item: (item[0], item[1], item[2]))
    chunks: list[dict[str, Any]] = []
    for chunk_id, (_, _, _, chunk) in enumerate(records):
        chunk["chunk_id"] = int(chunk_id)
        chunk["chunk_id_variant"] = str(variant)
        # Defensive native-type conversion for JSON and downstream contracts.
        chunk["page"] = int(chunk["page"])
        chunk["is_fallback_topic"] = bool(chunk["is_fallback_topic"])
        chunks.append(chunk)
    return chunks


def _write_jsonl(chunks: list[dict[str, Any]], path: Path) -> None:
    """Write UTF-8 JSONL, creating its parent directory inside the writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def _topic_count_rows(
    chunks_by_variant: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Build counts for every configured label plus the Other fallback."""
    configured = config.get_subtopics() if config.SUBTOPIC_PAGE_RANGES else list(config.TOPICS)
    topics = list(configured) + [FALLBACK_TOPIC]
    rows: list[dict[str, Any]] = []
    for variant, chunks in chunks_by_variant.items():
        counts: dict[str, int] = {}
        for chunk in chunks:
            counts[chunk["topic"]] = counts.get(chunk["topic"], 0) + 1
        for topic in topics:
            rows.append(
                {
                    "variant": variant,
                    "topic": topic,
                    "chunk_count": int(counts.get(topic, 0)),
                }
            )
        # Include manually approved labels not present in the initial taxonomy
        # only if the configured label mode permits them (normally none).
        for topic in sorted(set(counts) - set(topics)):
            rows.append(
                {
                    "variant": variant,
                    "topic": topic,
                    "chunk_count": int(counts[topic]),
                }
            )
    return rows


def build_chunks(variants: list[str] | None = None) -> dict[str, Any]:
    """Build and save chunks for all configured variants (or a selected subset).

    The function reloads topic_labels_review.csv on every call, so a manually
    edited final_topic column is respected immediately by regenerated chunks.
    """
    pages, page_to_topic = _read_inputs()
    selected_variants = list(config.CHUNK_VARIANTS) if variants is None else list(variants)
    unknown = sorted(set(selected_variants) - set(config.CHUNK_VARIANTS))
    if unknown:
        raise ValueError(f"Unknown chunk variants: {unknown}")
    if not selected_variants:
        raise ValueError("No chunk variants were selected.")

    chunks_by_variant: dict[str, list[dict[str, Any]]] = {}
    outputs: dict[str, str] = {}
    summary_rows: list[dict[str, Any]] = []

    for variant in selected_variants:
        variant_config = config.CHUNK_VARIANTS[variant]
        if variant_config.get("slide_based", False):
            records = _build_slide_variant(pages, page_to_topic, variant)
        else:
            records = _build_word_variant(
                pages=pages,
                page_to_topic=page_to_topic,
                variant=variant,
                size=int(variant_config["size"]),
                overlap=int(variant_config["overlap"]),
            )
        chunks = _assign_ids(records, variant)
        chunks_by_variant[variant] = chunks

        output_path = Path(config.DATA_PROCESSED) / config.CHUNKS_TEMPLATE.format(
            variant=variant
        )
        _write_jsonl(chunks, output_path)
        outputs[variant] = str(output_path)

        total_words = sum(len(chunk["text"].split()) for chunk in chunks)
        average_words = float(total_words / len(chunks)) if chunks else 0.0
        summary_rows.append(
            {
                "variant": variant,
                "chunk_count": int(len(chunks)),
                "avg_words_per_chunk": average_words,
                "output_path": str(output_path),
            }
        )
        print(
            f"Variant {variant}: chunks={len(chunks)}, "
            f"avg words/chunk={average_words:.2f}, saved={output_path}"
        )
        fallback_count = sum(
            1 for chunk in chunks if chunk["is_fallback_topic"]
        )
        print(
            f"Fallback subtopic 'Other' has {fallback_count} chunks — "
            "excluded from list_topics and classifier training."
        )

    summary = pd.DataFrame(summary_rows)
    topic_counts = pd.DataFrame(_topic_count_rows(chunks_by_variant))

    print("\nChunks per topic (including the Other fallback):")
    for variant in selected_variants:
        print(f"  [{variant}]")
        subset = topic_counts[topic_counts["variant"] == variant]
        for row in subset.itertuples(index=False):
            print(f"    {row.topic}: {int(row.chunk_count)} chunks")

    if "180_40" in chunks_by_variant and "slide" in chunks_by_variant:
        count_a = len(chunks_by_variant["180_40"])
        count_b = len(chunks_by_variant["slide"])
        denominator = max(count_a, count_b, 1)
        relative_difference = abs(count_a - count_b) / denominator
        tolerance = float(config.CHUNK_COUNT_SIMILARITY_TOLERANCE)
        if relative_difference <= tolerance:
            print(
                f"Note: 180_40 ≈ slide by chunk count "
                f"(relative difference={relative_difference:.1%}, "
                f"threshold={tolerance:.1%})."
            )
        else:
            print(
                f"Note: 180_40 and slide chunk counts are not approximately equal "
                f"(relative difference={relative_difference:.1%}, "
                f"threshold={tolerance:.1%})."
            )

    return {
        "chunks_by_variant": chunks_by_variant,
        "variant_summary": summary,
        "topic_counts": topic_counts,
        "outputs": outputs,
    }
