"""PDF extraction, page comparison, filtering, and text cleaning for Role A.

Stage 1b-i responsibilities:
- Extract every PDF page with PyMuPDF and pdfplumber.
- Compare both extractors on the same physical pages.
- Select one extraction per page using a documented deterministic rule.
- Detect slide titles from PyMuPDF's largest-font span.
- Remove repeated headers/footers only when their bounding-box location and
  per-file frequency satisfy the configured rules.
- Drop non-content pages by matching only the title or first non-empty line.
- Preserve slide titles and write UTF-8/Excel-compatible CSV outputs.

All page numbers returned or written by this module are 1-based.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import config
import pandas as pd


# ---------------------------------------------------------------------------
# Text and PDF extraction helpers
# ---------------------------------------------------------------------------


def _normalise_whitespace(value: str) -> str:
    """Collapse whitespace without changing the words or punctuation."""
    return " ".join(str(value or "").replace("\u00a0", " ").split())


def _first_nonempty_line(text: str) -> str:
    """Return the first non-empty extracted line, with whitespace normalised."""
    for line in (text or "").splitlines():
        cleaned = _normalise_whitespace(line)
        if cleaned:
            return cleaned
    return ""


def _word_count(text: str) -> int:
    return len((text or "").split())


def _weird_character_count(text: str) -> int:
    """Count replacement/square glyphs and non-printable non-whitespace chars."""
    explicit = set(config.PDF_WEIRD_CHARACTERS)
    return sum(
        1
        for char in (text or "")
        if not char.isspace()
        and (char in explicit or not char.isprintable() or unicodedata.category(char) == "Cc")
    )


def _page_quality_metrics(text: str) -> dict[str, float | int]:
    """Calculate comparable page-level extraction quality measures."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    short_lines = sum(
        1 for line in lines if len(line.split()) < config.PDF_SHORT_LINE_WORD_LIMIT
    )
    short_line_pct = 100.0 * short_lines / len(lines) if lines else 0.0

    non_whitespace_chars = [char for char in (text or "") if not char.isspace()]
    weird_chars = _weird_character_count(text)
    weird_char_pct = (
        100.0 * weird_chars / len(non_whitespace_chars)
        if non_whitespace_chars
        else 0.0
    )

    return {
        "word_count": _word_count(text),
        "short_line_pct": float(short_line_pct),
        "weird_char_pct": float(weird_char_pct),
    }


def _extract_title_from_dict(page_dict: dict[str, Any], fallback_text: str) -> tuple[str, str]:
    """Choose the largest-font text span, falling back to the first text line."""
    spans: list[tuple[float, int, str]] = []
    order = 0

    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = _normalise_whitespace(span.get("text", ""))
                if text:
                    try:
                        font_size = float(span.get("size", 0.0))
                    except (TypeError, ValueError):
                        font_size = 0.0
                    spans.append((font_size, order, text))
                    order += 1

    if spans:
        # max() preserves the earliest span in a tie by using -order.
        largest_span = max(spans, key=lambda item: (item[0], -item[1]))[2]
        if _word_count(largest_span) >= config.MIN_TITLE_WORDS:
            return largest_span, "largest_font_span"

    return _first_nonempty_line(fallback_text), "first_line_fallback"


def _extract_line_spans(page_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Return line text and bounding boxes from a PyMuPDF page dictionary."""
    extracted: list[dict[str, Any]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            text = _normalise_whitespace(
                " ".join(span.get("text", "") for span in line.get("spans", []))
            )
            if not text:
                continue
            bbox = line.get("bbox")
            usable_bbox = False
            if isinstance(bbox, (tuple, list)) and len(bbox) == 4:
                try:
                    x0, y0, x1, y1 = [float(value) for value in bbox]
                    usable_bbox = all(math.isfinite(v) for v in (x0, y0, x1, y1)) and y1 >= y0
                except (TypeError, ValueError):
                    usable_bbox = False
            extracted.append(
                {
                    "text": text,
                    "bbox": bbox if usable_bbox else None,
                }
            )
    return extracted


def _normalised_edge_key(line: str) -> str:
    """Normalise an edge line; changing page numbers share one frequency key."""
    normalised = _normalise_whitespace(line).casefold().strip()
    if re.fullmatch(config.PAGE_NUMBER_LINE_PATTERN, normalised, flags=re.IGNORECASE):
        return "__PAGE_NUMBER__"
    return normalised


def _extract_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract a PDF with both libraries and retain PyMuPDF layout metadata."""
    try:
        import fitz
    except ImportError as exc:  # pragma: no cover - environment-specific message
        raise ImportError(
            "PyMuPDF is required. Install the Role A requirements with "
            "`pip install -r requirements_roleA.txt`."
        ) from exc

    try:
        import pdfplumber
    except ImportError as exc:  # pragma: no cover - environment-specific message
        raise ImportError(
            "pdfplumber is required. Install the Role A requirements with "
            "`pip install -r requirements_roleA.txt`."
        ) from exc

    pymupdf_pages: list[dict[str, Any]] = []
    with fitz.open(str(pdf_path)) as document:
        for page_index in range(len(document)):
            pdf_page = document.load_page(page_index)
            pymupdf_pages.append(
                {
                    "raw_text": pdf_page.get_text("text") or "",
                    "page_dict": pdf_page.get_text("dict") or {},
                    "page_height": float(pdf_page.rect.height),
                }
            )

    pdfplumber_pages: list[str] = []
    with pdfplumber.open(str(pdf_path)) as document:
        for page in document.pages:
            pdfplumber_pages.append(page.extract_text() or "")

    if len(pymupdf_pages) != len(pdfplumber_pages):
        print(
            f"WARNING: page-count mismatch for {pdf_path.name}: "
            f"PyMuPDF={len(pymupdf_pages)}, pdfplumber={len(pdfplumber_pages)}. "
            "Missing extractor pages will be represented as empty text."
        )

    page_count = max(len(pymupdf_pages), len(pdfplumber_pages))
    pages: list[dict[str, Any]] = []

    for page_index in range(page_count):
        pymupdf_item = (
            pymupdf_pages[page_index] if page_index < len(pymupdf_pages) else {}
        )
        pdfplumber_text = (
            pdfplumber_pages[page_index] if page_index < len(pdfplumber_pages) else ""
        )
        pymupdf_text = pymupdf_item.get("raw_text", "")
        page_dict = pymupdf_item.get("page_dict", {})
        title, title_method = _extract_title_from_dict(page_dict, pymupdf_text)

        pages.append(
            {
                "source": pdf_path.name,
                "page": int(page_index + 1),
                "raw_text_pymupdf": pymupdf_text,
                "raw_text_pdfplumber": pdfplumber_text,
                "page_dict": page_dict,
                "page_height": pymupdf_item.get("page_height"),
                "title": title,
                "title_method": title_method,
            }
        )

    return pages


# ---------------------------------------------------------------------------
# Extraction comparison and deterministic per-page source selection
# ---------------------------------------------------------------------------


def _aggregate_extractor_metrics(
    page_records: list[dict[str, Any]], extractor: str
) -> dict[str, Any]:
    metric_rows = [
        _page_quality_metrics(page[f"raw_text_{extractor}"])
        for page in page_records
    ]
    page_count = len(metric_rows)
    return {
        "extractor": extractor,
        "pages_compared": int(page_count),
        "avg_words_per_page": (
            float(sum(row["word_count"] for row in metric_rows) / page_count)
            if page_count
            else 0.0
        ),
        "short_lines_pct": (
            float(sum(row["short_line_pct"] for row in metric_rows) / page_count)
            if page_count
            else 0.0
        ),
        "weird_characters_pct": (
            float(sum(row["weird_char_pct"] for row in metric_rows) / page_count)
            if page_count
            else 0.0
        ),
    }


def _choose_extractor(page: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Select the cleaner text for one page using an explicit tie-break rule.

    Lowest weird-character percentage wins; then lowest short-line percentage;
    then highest word count. Exact ties go to PyMuPDF for deterministic output.
    """
    candidates = []
    for extractor, priority in (("pymupdf", 0), ("pdfplumber", 1)):
        text = page[f"raw_text_{extractor}"]
        metrics = _page_quality_metrics(text)
        quality_key = (
            float(metrics["weird_char_pct"]),
            float(metrics["short_line_pct"]),
            -int(metrics["word_count"]),
            priority,
        )
        candidates.append((quality_key, extractor, text, metrics))

    _, chosen_name, chosen_text, chosen_metrics = min(candidates, key=lambda item: item[0])
    return chosen_name, chosen_text, chosen_metrics


def _print_extraction_comparison(
    all_pages: list[dict[str, Any]], metrics_df: pd.DataFrame
) -> None:
    print("\nPDF extraction comparison (same physical pages):")
    if metrics_df.empty:
        print("No extraction metrics available.")
    else:
        for row in metrics_df.to_dict(orient="records"):
            print(
                f"  {row['extractor']}: "
                f"avg words/page={row['avg_words_per_page']:.2f}, "
                f"short lines (< {config.PDF_SHORT_LINE_WORD_LIMIT} words)="
                f"{row['short_lines_pct']:.2f}%, "
                f"weird characters={row['weird_characters_pct']:.4f}%"
            )

    lookup = {(page["source"], page["page"]): page for page in all_pages}
    print("\nThree side-by-side extraction samples:")
    for sample_name, (source, page_num) in config.PDF_COMPARISON_SAMPLE_PAGES.items():
        page = lookup.get((source, int(page_num)))
        print(f"\n--- {sample_name.upper()}: {source}, page {page_num} ---")
        if page is None:
            print("Sample page is not present in the input PDFs.")
            continue
        for label, field in (
            ("PyMuPDF", "raw_text_pymupdf"),
            ("pdfplumber", "raw_text_pdfplumber"),
        ):
            value = page[field] or "[No text extracted]"
            print(f"\n[{label}]\n{value[:config.PDF_SAMPLE_MAX_CHARS]}")
            if len(value) > config.PDF_SAMPLE_MAX_CHARS:
                print("[sample truncated for console display]")


# ---------------------------------------------------------------------------
# Repeated header/footer detection and removal
# ---------------------------------------------------------------------------


def _edge_candidates_for_page(page: dict[str, Any]) -> tuple[dict[str, set[str]], bool]:
    """Find top/bottom lines from bounding boxes, with first/last fallback."""
    candidates: dict[str, set[str]] = {"header": set(), "footer": set()}
    line_spans = _extract_line_spans(page.get("page_dict", {}))
    usable_bbox_seen = any(item["bbox"] is not None for item in line_spans)

    page_height = page.get("page_height")
    try:
        height = float(page_height)
    except (TypeError, ValueError):
        height = 0.0

    if usable_bbox_seen and height > 0:
        for item in line_spans:
            bbox = item["bbox"]
            if bbox is None:
                continue
            midpoint_y = (float(bbox[1]) + float(bbox[3])) / 2.0
            key = _normalised_edge_key(item["text"])
            if not key:
                continue
            if midpoint_y < height * config.HEADER_ZONE_FRAC:
                candidates["header"].add(key)
            elif midpoint_y > height * config.FOOTER_ZONE_FRAC:
                candidates["footer"].add(key)
        return candidates, True

    # Fallback is deliberately limited to the first and last non-empty lines.
    selected_text = page.get("raw_text_selected", "")
    nonempty_lines = [
        _normalise_whitespace(line)
        for line in selected_text.splitlines()
        if _normalise_whitespace(line)
    ]
    if nonempty_lines:
        candidates["header"].add(_normalised_edge_key(nonempty_lines[0]))
        candidates["footer"].add(_normalised_edge_key(nonempty_lines[-1]))
    return candidates, False


def _detect_repeated_edges(
    pages: list[dict[str, Any]],
) -> tuple[dict[str, set[str]], dict[tuple[str, str], dict[str, Any]]]:
    """Detect edge text repeated on the configured fraction of one PDF's pages."""
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        by_source[page["source"]].append(page)

    repeated_by_source: dict[str, set[str]] = {}
    details: dict[tuple[str, str], dict[str, Any]] = {}

    for source, source_pages in by_source.items():
        occurrences: dict[tuple[str, str], set[int]] = defaultdict(set)
        display_text: dict[tuple[str, str], str] = {}

        for page in source_pages:
            edge_candidates, _ = _edge_candidates_for_page(page)
            page["_edge_candidates"] = edge_candidates
            for zone, keys in edge_candidates.items():
                for key in keys:
                    occurrences[(zone, key)].add(int(page["page"]))
                    display_text.setdefault((zone, key), key)

        threshold = max(
            1,
            int(math.ceil(config.MIN_REPEAT_HEADER_FRAC * len(source_pages))),
        )
        repeated_keys: set[str] = set()
        for (zone, key), page_numbers in occurrences.items():
            if len(page_numbers) >= threshold:
                repeated_keys.add(f"{zone}::{key}")
                details[(source, f"{zone}::{key}")] = {
                    "source": source,
                    "zone": zone,
                    "line": display_text[(zone, key)],
                    "pages_count": int(len(page_numbers)),
                    "total_pages": int(len(source_pages)),
                    "repeat_fraction": float(len(page_numbers) / len(source_pages)),
                    "page_numbers": ",".join(str(n) for n in sorted(page_numbers)),
                }
        repeated_by_source[source] = repeated_keys

    return repeated_by_source, details


def _remove_repeated_edges(
    page: dict[str, Any], repeated_by_source: dict[str, set[str]]
) -> tuple[str, list[dict[str, str]]]:
    """Remove only page-specific edge candidates that repeat often enough."""
    lines = (page.get("raw_text_selected", "") or "").splitlines()
    edge_candidates = page.get("_edge_candidates", {"header": set(), "footer": set()})
    repeated = repeated_by_source.get(page["source"], set())
    removed: list[dict[str, str]] = []

    # Protect the detected slide title even if it also appears in an edge zone.
    protected_title = (
        _normalise_whitespace(page.get("title", "")).casefold()
        if page.get("title_method") == "largest_font_span"
        else ""
    )

    for zone in ("header", "footer"):
        for key in sorted(edge_candidates.get(zone, set())):
            if f"{zone}::{key}" not in repeated:
                continue
            if key == "__PAGE_NUMBER__":
                match_indices = [
                    index
                    for index, line in enumerate(lines)
                    if _normalised_edge_key(line) == key
                ]
            else:
                match_indices = [
                    index
                    for index, line in enumerate(lines)
                    if _normalised_edge_key(line) == key
                    and _normalise_whitespace(line).casefold() != protected_title
                ]
            if not match_indices:
                continue

            # Header is normally first in extraction order; footer is last.
            remove_index = match_indices[0] if zone == "header" else match_indices[-1]
            removed_line = _normalise_whitespace(lines[remove_index])
            lines.pop(remove_index)
            removed.append({"zone": zone, "line": removed_line})

    return "\n".join(lines), removed


# ---------------------------------------------------------------------------
# Slide text cleaning and non-content-page filtering
# ---------------------------------------------------------------------------


def _is_bullet_line(line: str) -> bool:
    return bool(re.match(config.BULLET_LINE_PATTERN, line))


def _looks_like_heading(line: str) -> bool:
    words = line.split()
    if not words or len(words) > config.HEADING_MAX_WORDS:
        return False
    if line.endswith(":") or line.isupper():
        return True
    # Short title-case lines are more likely to be headings than wrapped prose.
    if len(words) <= 3 and all(word[:1].isupper() for word in words if word):
        return True
    return False


def _join_broken_lines(text: str, title: str = "") -> str:
    """Join wrapped prose and bullet continuations while keeping titles visible."""
    raw_lines = [line.replace("\u00a0", " ").strip() for line in (text or "").splitlines()]
    paragraphs: list[str] = []
    current = ""
    title_key = _normalise_whitespace(title).casefold()

    def flush() -> None:
        nonlocal current
        if current.strip():
            paragraphs.append(_normalise_whitespace(current))
        current = ""

    for raw_line in raw_lines:
        line = _normalise_whitespace(raw_line)
        if not line:
            flush()
            continue

        if title_key and line.casefold() == title_key:
            flush()
            paragraphs.append(line)
            continue

        if _is_bullet_line(line):
            flush()
            current = line
            continue

        if not current:
            current = line
            continue

        current_is_bullet = _is_bullet_line(current)
        if _looks_like_heading(line) and not current_is_bullet:
            flush()
            current = line
            continue

        if current.endswith("-"):
            current = current[:-1] + line
        elif current_is_bullet:
            current = f"{current} {line}"
        elif current.endswith(('.', '!', '?', ':', ';')):
            flush()
            current = line
        else:
            current = f"{current} {line}"

    flush()
    cleaned = "\n".join(paragraphs)

    # The title is intentionally retained even if extraction placed it outside
    # the selected text order or the line-joining heuristic merged it.
    if title and title.casefold() not in cleaned.casefold():
        cleaned = f"{title}\n{cleaned}" if cleaned else title

    return cleaned.strip()


def _match_noncontent_pattern(
    page_num: int, title: str, first_line: str
) -> str | None:
    """Match configured patterns against title/first line only (ADD-24)."""
    candidate_fields = (title or "", first_line or "")
    for pattern in config.NON_CONTENT_PAGE_PATTERNS:
        if pattern.get("page1_only", False) and int(page_num) != 1:
            continue
        if any(
            re.search(pattern["regex"], field, flags=re.IGNORECASE)
            for field in candidate_fields
        ):
            return str(pattern["name"])
    return None


# ---------------------------------------------------------------------------
# Reporting and output files
# ---------------------------------------------------------------------------


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV that opens correctly in Excel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _print_slide_titles(pages: list[dict[str, Any]]) -> None:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        by_source[page["source"]].append(page)

    print("\nSlide title detection (1-based page numbers):")
    for source in sorted(by_source):
        file_pages = sorted(by_source[source], key=lambda item: item["page"])
        largest_span_count = sum(
            page["title_method"] == "largest_font_span" for page in file_pages
        )
        fallback_count = len(file_pages) - largest_span_count
        print(f"\n{source}: {len(file_pages)} pages")
        for page in file_pages:
            print(
                f"  (page={page['page']}, title={page['title']!r}, "
                f"method={page['title_method']})"
            )
        print(
            f"  title method counts: largest_font_span={largest_span_count}, "
            f"first_line_fallback={fallback_count}"
        )


def _print_page_sanity_check(pages: list[dict[str, Any]]) -> None:
    print("\nPage-number sanity check (first 3 pages per file; pages are 1-based):")
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        by_source[page["source"]].append(page)
    for source in sorted(by_source):
        for page in sorted(by_source[source], key=lambda item: item["page"])[:3]:
            print(
                f"  (source={source!r}, page={int(page['page'])}, "
                f"first_line={page['first_line']!r})"
            )


def _print_near_empty_pages(kept_pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    near_empty = [
        page
        for page in kept_pages
        if _word_count(page.get("clean_text", "")) < config.MIN_PAGE_WORDS
    ]
    print(f"\nPages with < MIN_PAGE_WORDS words: {len(near_empty)}")
    for page in near_empty:
        print(
            f"  (source={page['source']}, page={page['page']}, "
            f"word_count={_word_count(page.get('clean_text', ''))}, "
            f"first_50_chars={page.get('clean_text', '')[:50]!r})"
        )
    return near_empty


def _build_page_frames(
    page_records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create all-page, retained-page, and dropped-page dataframes."""
    serialised_rows: list[dict[str, Any]] = []
    for page in sorted(page_records, key=lambda item: (item["source"], item["page"])):
        clean_text = page.get("clean_text", "")
        words = _word_count(clean_text)
        serialised_rows.append(
            {
                "page_id": f"{page['source']}::p{int(page['page']):04d}",
                "source": str(page["source"]),
                "page": int(page["page"]),
                "title": str(page.get("title", "")),
                "title_method": str(page.get("title_method", "")),
                "first_line": str(page.get("first_line", "")),
                "selected_extractor": str(page.get("selected_extractor", "")),
                "is_content": bool(page.get("is_content", True)),
                "drop_reason": str(page.get("drop_reason") or ""),
                "text": str(clean_text),
                "raw_text_selected": str(page.get("raw_text_selected", "")),
                "raw_text_pymupdf": str(page.get("raw_text_pymupdf", "")),
                "raw_text_pdfplumber": str(page.get("raw_text_pdfplumber", "")),
                "word_count": int(words),
                "char_count": int(len(clean_text)),
                "is_near_empty": bool(
                    words < config.MIN_PAGE_WORDS
                    or len(clean_text) < config.MIN_PAGE_CHARS
                ),
            }
        )

    all_pages_df = pd.DataFrame(serialised_rows)
    if all_pages_df.empty:
        kept_df = all_pages_df.copy()
        dropped_df = all_pages_df.copy()
    else:
        kept_df = all_pages_df[all_pages_df["is_content"]].copy().reset_index(drop=True)
        dropped_df = all_pages_df[~all_pages_df["is_content"]].copy().reset_index(drop=True)
    return all_pages_df, kept_df, dropped_df


def _write_outputs(
    all_pages_df: pd.DataFrame,
    kept_pages_df: pd.DataFrame,
    dropped_pages_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    header_footer_df: pd.DataFrame,
) -> dict[str, str]:
    """Persist preprocessing outputs; directories are created only here."""
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cleaned_pages": config.DATA_PROCESSED / "cleaned_pages.csv",
        "all_pages": config.DATA_PROCESSED / "preprocessing_all_pages.csv",
        "dropped_pages": config.DATA_PROCESSED / "preprocessing_dropped_pages.csv",
        "extractor_metrics": config.DATA_PROCESSED / "pdf_extraction_metrics.csv",
        "header_footer_drops": config.DATA_PROCESSED / "preprocessing_header_footer_drops.csv",
    }

    _write_csv(kept_pages_df, outputs["cleaned_pages"])
    _write_csv(all_pages_df, outputs["all_pages"])
    _write_csv(dropped_pages_df, outputs["dropped_pages"])
    _write_csv(metrics_df, outputs["extractor_metrics"])
    _write_csv(header_footer_df, outputs["header_footer_drops"])

    return {key: str(value) for key, value in outputs.items()}


# ---------------------------------------------------------------------------
# Public Stage 1b-i entry point
# ---------------------------------------------------------------------------


def run_preprocessing() -> dict[str, Any]:
    """Extract, compare, clean, filter, report, and save all course PDF pages.

    Returns a dictionary of computed summaries and DataFrames for notebook
    display. This function does not train models, label topics, or create chunks.
    """
    raw_dir = Path(config.DATA_RAW)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw PDF directory does not exist: {raw_dir}")

    pdf_paths = sorted(path for path in raw_dir.glob("*.pdf") if path.is_file())
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {raw_dir}")

    page_records: list[dict[str, Any]] = []
    file_page_counts: dict[str, int] = {}

    print(f"Reading course PDFs from: {raw_dir}")
    for pdf_path in pdf_paths:
        extracted_pages = _extract_pdf_pages(pdf_path)
        file_page_counts[pdf_path.name] = len(extracted_pages)
        page_records.extend(extracted_pages)

    total_pages = sum(file_page_counts.values())
    print("\nDataset inventory computed from the files on disk:")
    print(f"  Number of PDF files: {len(pdf_paths)}")
    print(f"  Number of pages: {total_pages}")
    for source in sorted(file_page_counts):
        print(f"  {source}: {file_page_counts[source]} pages")

    # Compute extraction metrics over the same page set for each extractor.
    metric_rows = [
        _aggregate_extractor_metrics(page_records, "pymupdf"),
        _aggregate_extractor_metrics(page_records, "pdfplumber"),
    ]
    metrics_df = pd.DataFrame(metric_rows)

    # Select one extractor independently for every physical page.
    selected_counts: Counter[str] = Counter()
    for page in page_records:
        selected_name, selected_text, selected_metrics = _choose_extractor(page)
        page["selected_extractor"] = selected_name
        page["raw_text_selected"] = selected_text
        page["selection_metrics"] = selected_metrics
        selected_counts[selected_name] += 1
        page["first_line"] = _first_nonempty_line(selected_text)

    print(
        "\nPer-page extractor selection rule: lowest weird-character percentage; "
        "then lowest short-line percentage; then highest word count; exact ties "
        "go to PyMuPDF."
    )
    print(
        f"Selected PyMuPDF for {selected_counts['pymupdf']} pages and "
        f"pdfplumber for {selected_counts['pdfplumber']} pages."
    )
    _print_extraction_comparison(page_records, metrics_df)

    # Identify repeated edge text per source. Only text in top/bottom zones (or
    # first/last fallback when layout boxes are unavailable) can be removed.
    repeated_by_source, header_footer_details = _detect_repeated_edges(page_records)
    header_footer_drop_rows: list[dict[str, Any]] = []
    removed_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for page in page_records:
        text_without_edges, removed = _remove_repeated_edges(page, repeated_by_source)
        page["text_without_repeated_edges"] = text_without_edges
        # If the max-font span was too short and title detection fell back,
        # refresh that fallback after repeated page furniture has been removed.
        content_first_line = _first_nonempty_line(text_without_edges)
        if page.get("title_method") == "first_line_fallback" and content_first_line:
            page["title"] = content_first_line
        page["first_line"] = content_first_line
        for item in removed:
            removed_by_source[page["source"]].append(item)
            detail_key = f"{item['zone']}::{_normalised_edge_key(item['line'])}"
            detail = header_footer_details.get((page["source"], detail_key), {})
            header_footer_drop_rows.append(
                {
                    "source": page["source"],
                    "page": int(page["page"]),
                    "zone": item["zone"],
                    "line": item["line"],
                    "pages_count": int(detail.get("pages_count", 0)),
                    "total_pages": int(detail.get("total_pages", 0)),
                    "repeat_fraction": float(detail.get("repeat_fraction", 0.0)),
                }
            )

    print("\nRepeated header/footer lines dropped per file:")
    for source in sorted(file_page_counts):
        items = removed_by_source.get(source, [])
        if not items:
            print(f"  {source}: none")
            continue
        grouped_removed: dict[tuple[str, str], list[str]] = defaultdict(list)
        for item in items:
            key = _normalised_edge_key(item["line"])
            grouped_removed[(item["zone"], key)].append(item["line"])
        print(f"  {source}:")
        for (zone, key), actual_lines in sorted(grouped_removed.items()):
            examples = sorted(set(actual_lines))[:3]
            detail = header_footer_details.get((source, f"{zone}::{key}"), {})
            page_count = int(detail.get("pages_count", len(actual_lines)))
            if key == "__PAGE_NUMBER__":
                print(
                    f"    {zone.upper()}: page-number line pattern "
                    f"(examples={examples!r}, pages={page_count})"
                )
            else:
                print(
                    f"    {zone.upper()}: {examples[0]!r} "
                    f"(pages={page_count})"
                )

    # Print titles and first-line sanity checks after repeated page furniture
    # has been removed, so short-title fallbacks are not mistaken for headers.
    _print_slide_titles(page_records)
    _print_page_sanity_check(page_records)

    # Clean text and match non-content rules on only title or first line.
    dropped_page_messages: list[dict[str, Any]] = []
    for page in page_records:
        first_line = page["first_line"]
        clean_text = _join_broken_lines(page["text_without_repeated_edges"], page["title"])
        page["clean_text"] = clean_text

        matched_pattern = _match_noncontent_pattern(
            page_num=page["page"],
            title=page["title"],
            first_line=first_line,
        )
        page["is_content"] = matched_pattern is None
        page["drop_reason"] = matched_pattern

        if matched_pattern is not None:
            message = {
                "source": page["source"],
                "page": int(page["page"]),
                "title_text": page["title"],
                "matched_pattern": matched_pattern,
            }
            dropped_page_messages.append(message)
            print(
                "Dropped non-content page: "
                f"(source={message['source']!r}, page={message['page']}, "
                f"title_text={message['title_text']!r}, "
                f"matched_pattern={message['matched_pattern']!r})"
            )

    all_pages_df, kept_pages_df, dropped_pages_df = _build_page_frames(page_records)

    kept_page_records = [page for page in page_records if page["is_content"]]
    near_empty_pages = _print_near_empty_pages(kept_page_records)

    header_footer_df = pd.DataFrame(
        header_footer_drop_rows,
        columns=[
            "source",
            "page",
            "zone",
            "line",
            "pages_count",
            "total_pages",
            "repeat_fraction",
        ],
    )
    outputs = _write_outputs(
        all_pages_df=all_pages_df,
        kept_pages_df=kept_pages_df,
        dropped_pages_df=dropped_pages_df,
        metrics_df=metrics_df,
        header_footer_df=header_footer_df,
    )

    summary = {
        "pdf_files": int(len(pdf_paths)),
        "total_pages": int(total_pages),
        "retained_pages": int(len(kept_pages_df)),
        "dropped_noncontent_pages": int(len(dropped_pages_df)),
        "near_empty_retained_pages": int(len(near_empty_pages)),
        "selected_pymupdf_pages": int(selected_counts["pymupdf"]),
        "selected_pdfplumber_pages": int(selected_counts["pdfplumber"]),
    }

    print("\nPreprocessing output files:")
    for key, value in outputs.items():
        print(f"  {key}: {value}")
    print("\nComputed summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    # Return a few small before/after examples for the notebook. The configured
    # comparison pages are used when available; other pages are not fabricated.
    before_after_samples: list[dict[str, Any]] = []
    page_lookup = {(p["source"], p["page"]): p for p in page_records}
    for sample_name, (source, page_num) in config.PDF_COMPARISON_SAMPLE_PAGES.items():
        page = page_lookup.get((source, int(page_num)))
        if page is not None:
            before_after_samples.append(
                {
                    "sample_name": sample_name,
                    "source": source,
                    "page": int(page_num),
                    "selected_extractor": page["selected_extractor"],
                    "is_content": bool(page["is_content"]),
                    "drop_reason": page["drop_reason"] or "",
                    "before": page["raw_text_selected"],
                    "after": page["clean_text"],
                }
            )

    return {
        "summary": summary,
        "file_page_counts": file_page_counts,
        "extractor_metrics": metrics_df,
        "all_pages": all_pages_df,
        "cleaned_pages": kept_pages_df,
        "dropped_pages": dropped_pages_df,
        "header_footer_drops": header_footer_df,
        "dropped_page_details": dropped_page_messages,
        "before_after_samples": before_after_samples,
        "outputs": outputs,
    }
