"""Contract-compatible placeholder retrieval implementation for integration.

The returned records are synthetic and must never be treated as lecture data.
This module intentionally avoids importing PyTorch or loading any model.
"""

import config


_STUB_SOURCE = "STUB_ONLY (synthetic placeholder; not a real PDF)"


def list_topics():
    """Return topics represented by the stub, excluding the 'Other' fallback."""
    if config.SUBTOPIC_PAGE_RANGES:
        return config.get_subtopics()
    # Only these four topics are covered by the lecture PDFs currently in scope.
    return list(config.TOPICS[:4])


def retrieve(query: str, k: int = 3, topic: str | None = None) -> list[dict]:
    """Return deterministic synthetic rows matching the Role A contract."""
    if k <= 0:
        return []

    topics = list_topics()
    if topic is not None:
        matching_topics = [item for item in topics if item.casefold() == topic.casefold()]
        if not matching_topics:
            return []
        topics = matching_topics

    rows = []
    for index, topic_name in enumerate(topics):
        rows.append(
            {
                "chunk_id": int(index),
                "source": _STUB_SOURCE,
                "page": int(index + 1),
                "topic": str(topic_name),
                "text": (
                    f"[STUB] Placeholder retrieval result for {topic_name!r}. "
                    "Replace this synthetic text when the real index is built."
                ),
                "score": float(1.0 / (index + 1)),
            }
        )

    return rows[: int(k)]
