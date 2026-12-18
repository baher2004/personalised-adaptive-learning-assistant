"""Weak topic labeling and manual-review CSV generation for Role A.

The configured page ranges are 1-based and inclusive.  When subtopic ranges
are present, every retained page receives exactly one subtopic label or the
"Other" fallback; broad TOPICS are never mixed into that label set.

When ranges are empty, this module uses only config.TOPICS, preferring
keyword evidence from the cleaned text and then FILE_TOPIC_PRIOR as a fallback.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import config
import pandas as pd


REVIEW_COLUMNS = [
    "page_id",
    "source",
    "page",
    "weak_topic",
    "final_topic",
    "first_line",
    "text_snippet",
]
FALLBACK_TOPIC = "Other"


def _normalise_text(value: Any) -> str:
    """Convert a CSV cell to normalised text without consulting audit columns."""
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).replace("\u00a0", " ").split())


def _first_line(text: str) -> str:
    """Return the first non-empty line from the cleaned `text` field."""
    for line in str(text or "").splitlines():
        line = _normalise_text(line)
        if line:
            return line
    return ""


def _validate_page_ranges() -> None:
    """Reject invalid or overlapping inclusive ranges before assigning labels."""
    for source, ranges in config.SUBTOPIC_PAGE_RANGES.items():
        occupied: dict[int, str] = {}
        for topic, bounds in ranges.items():
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError(
                    f"Invalid page range for {source!r}/{topic!r}: {bounds!r}"
                )
            start, end = bounds
            if not isinstance(start, int) or not isinstance(end, int):
                raise TypeError(
                    f"Page ranges must contain integer values: {source!r}/{topic!r}"
                )
            if start < 1 or end < start:
                raise ValueError(
                    f"Page ranges must be positive and inclusive: "
                    f"{source!r}/{topic!r}={bounds!r}"
                )
            for page_num in range(start, end + 1):
                previous = occupied.get(page_num)
                if previous is not None:
                    raise ValueError(
                        f"Overlapping page ranges in {source!r}, page {page_num}: "
                        f"{previous!r} and {topic!r}"
                    )
                occupied[page_num] = topic


def _label_from_ranges(source: str, page_num: int) -> str:
    """Return the configured subtopic for a source/page or Other."""
    for topic, (start, end) in config.SUBTOPIC_PAGE_RANGES.get(source, {}).items():
        if int(start) <= page_num <= int(end):
            return str(topic)
    return FALLBACK_TOPIC


def _label_from_big_topics(text: str, source: str) -> str:
    """Fallback mode used only when SUBTOPIC_PAGE_RANGES is empty."""
    scores: dict[str, int] = {}
    searchable = text.casefold()
    for topic in config.TOPICS:
        rules = config.TOPIC_KEYWORD_RULES.get(topic, [])
        score = 0
        for pattern in rules:
            if re.search(pattern, searchable, flags=re.IGNORECASE):
                score += 1
        if score:
            scores[topic] = score
    if scores:
        # Config order is the deterministic tie-breaker.
        order = {topic: index for index, topic in enumerate(config.TOPICS)}
        return min(scores, key=lambda topic: (-scores[topic], order[topic]))

    prior = config.FILE_TOPIC_PRIOR.get(Path(source).name)
    if prior in config.TOPICS:
        return str(prior)
    return FALLBACK_TOPIC


def _read_cleaned_pages(path: Path) -> pd.DataFrame:
    """Read the preprocessing output and validate its required identity fields."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned page file not found: {path}. Run Stage 1b-i preprocessing first."
        )
    pages = pd.read_csv(path, encoding="utf-8-sig")
    required = {"page_id", "source", "page", "text"}
    missing = required.difference(pages.columns)
    if missing:
        raise ValueError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )
    if pages.empty:
        raise ValueError(f"No retained pages found in {path}")

    pages = pages.copy()
    pages["source"] = pages["source"].astype(str)
    pages["page"] = pd.to_numeric(pages["page"], errors="raise").astype(int)
    if (pages["page"] < 1).any():
        raise ValueError("Page numbers must be 1-based positive integers.")
    pages["page_id"] = pages["page_id"].astype(str)
    if pages["page_id"].duplicated().any():
        duplicates = pages.loc[pages["page_id"].duplicated(), "page_id"].tolist()
        raise ValueError(f"Duplicate page_id values in cleaned_pages.csv: {duplicates[:5]}")
    if pages.duplicated(subset=["source", "page"]).any():
        raise ValueError("Duplicate (source, page) pairs in cleaned_pages.csv.")

    # `text` is the only content field used for labeling.  raw_text_* columns,
    # title, and selected-extractor fields are deliberately ignored here.
    pages["clean_text_for_label"] = pages["text"].fillna("").astype(str)
    return pages.sort_values(["source", "page"], kind="stable").reset_index(drop=True)


def _existing_final_labels(path: Path) -> dict[str, str]:
    """Preserve non-empty manual labels if this review CSV already exists."""
    if not path.is_file():
        return {}
    existing = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    if not {"page_id", "final_topic"}.issubset(existing.columns):
        return {}
    preserved: dict[str, str] = {}
    for row in existing[["page_id", "final_topic"]].itertuples(index=False):
        page_id = str(row.page_id).strip()
        final_topic = str(row.final_topic).strip()
        if page_id and final_topic:
            preserved[page_id] = final_topic
    return preserved


def create_topic_label_review(
    preserve_existing_final: bool = True,
) -> dict[str, Any]:
    """Create/update topic_labels_review.csv and report weak-label coverage.

    `final_topic` starts empty for new pages.  Existing non-empty manual labels
    are preserved by page_id when this function is rerun, avoiding accidental
    loss of human review decisions.
    """
    _validate_page_ranges()
    pages = _read_cleaned_pages(Path(config.CLEANED_PAGES_PATH))
    output_path = Path(config.TOPIC_LABELS_REVIEW_PATH)
    preserved = _existing_final_labels(output_path) if preserve_existing_final else {}

    rows: list[dict[str, Any]] = []
    ranges_enabled = bool(config.SUBTOPIC_PAGE_RANGES)
    for page in pages.itertuples(index=False):
        source = str(page.source)
        page_num = int(page.page)
        text = str(page.clean_text_for_label)
        if ranges_enabled:
            weak_topic = _label_from_ranges(source, page_num)
        else:
            weak_topic = _label_from_big_topics(text, source)

        final_topic = preserved.get(str(page.page_id), "")
        # A snippet and first line are both derived from the cleaned `text`
        # column only; raw extraction columns are audit-only.
        first_line = _first_line(text)
        snippet = _normalise_text(text)[: int(config.LABEL_TEXT_SNIPPET_CHARS)]
        rows.append(
            {
                "page_id": str(page.page_id),
                "source": source,
                "page": page_num,
                "weak_topic": str(weak_topic),
                "final_topic": str(final_topic),
                "first_line": first_line,
                "text_snippet": snippet,
            }
        )

    review = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(output_path, index=False, encoding="utf-8-sig")

    topic_names = config.get_subtopics() if ranges_enabled else list(config.TOPICS)
    counts = review["weak_topic"].value_counts().to_dict()
    count_rows = [
        {"topic": topic, "page_count": int(counts.get(topic, 0))}
        for topic in topic_names
    ]
    other_page_count = int(counts.get(FALLBACK_TOPIC, 0))
    count_rows.append({"topic": FALLBACK_TOPIC, "page_count": other_page_count})
    topic_counts = pd.DataFrame(count_rows)

    print("Weak-label page counts:")
    for row in count_rows:
        print(f"  {row['topic']}: {row['page_count']} pages")

    empty_final = int(review["final_topic"].astype(str).str.strip().eq("").sum())
    total_pages = int(len(review))
    print(
        f"WARNING: {empty_final}/{total_pages} pages have empty final_topic "
        "— fallback to weak_topic"
    )
    print(f"Topic-label review CSV saved: {output_path}")

    return {
        "pages": review,
        "topic_counts": topic_counts,
        "summary": {
            "pages": total_pages,
            "subtopic_ranges_enabled": bool(ranges_enabled),
            "other_pages": other_page_count,
            "empty_final_topic_pages": empty_final,
            "preserved_manual_labels": int(len(preserved)),
            "output_path": str(output_path),
        },
    }
